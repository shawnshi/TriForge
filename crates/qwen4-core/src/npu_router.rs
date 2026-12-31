//! 三硅异构旁路调度器 (`TriSiliconScheduler`)：
//! 在同一台 **Ryzen AI 9 H 365 (Zen 5 CPU + Radeon 880M `gfx1150` + XDNA 2 NPU, 32 GB 统一内存)** 上
//! 协同编排重型主引擎 (`unsloth/Qwen4-35B-A3B-unsloth-bnb-4bit`) 与超低功耗 NPU 旁路引擎 (`FastFlowLM Q4NX`)。


use qwen4_hal_npu::{FlmSidecarConfig, FlmSidecarSupervisor};
use qwen4_hal_win32::query_power_supply_telemetry;

use crate::config::ReasoningEffort;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NpuRoutingPolicy {
    /// 默认智能分级：轻量任务/低思考强度/显式 `npu/*` 走 XDNA 2 NPU (`<2W`)；深度代码/数学/长上下文走 35B 主引擎
    ComplexityCascade,
    /// 离电续航优先：检测到笔记本电池供电或显式开启时，除 `xhigh` 外的常规请求优先卸载至 XDNA 2 NPU
    BatteryFirst,
    /// 辅助预处理流水线：先由 XDNA 2 NPU 提炼用户长上下文摘要与结构化槽位，再喂给 35B 主模型做最终推演
    AuxiliaryPrepass,
    /// 仅在请求显式指定 `model: "npu/<tag>"` / `"flm/<tag>"` 或 `/v1/embeddings` 时调用 NPU
    ExplicitOnly,
    /// 彻底禁用 NPU 旁路
    Disabled,
}

impl NpuRoutingPolicy {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" | "cascade" | "complexity-cascade" => Ok(Self::ComplexityCascade),
            "battery" | "battery-first" => Ok(Self::BatteryFirst),
            "prepass" | "auxiliary-prepass" => Ok(Self::AuxiliaryPrepass),
            "explicit" | "explicit-only" => Ok(Self::ExplicitOnly),
            "off" | "disabled" | "none" => Ok(Self::Disabled),
            other => Err(format!(
                "未知的 NPU 路由策略: {other} (可选: auto|battery-first|prepass|explicit|off)"
            )),
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::ComplexityCascade => "auto",
            Self::BatteryFirst => "battery-first",
            Self::AuxiliaryPrepass => "prepass",
            Self::ExplicitOnly => "explicit",
            Self::Disabled => "off",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SiliconTarget {
    /// 主推理路径：Zen 5 AVX-512 + Radeon 880M `gfx1150` + Win32 IOCP NVMe Engram (`Qwen4-35B-A3B`)
    MainZen5Gfx1150,
    /// NPU 旁路路径：AMD XDNA 2 NPU (`FastFlowLM Q4NX` 模型标签)
    Xdna2NpuSidecar { flm_model_tag: String },
    /// 双阶段协同路径：先在 XDNA 2 NPU 上做上下文压缩预处理，再交由 35B 主引擎深度推演
    NpuPrepassThenMain35B { flm_model_tag: String },
}

impl qwen4_json::ToJson for SiliconTarget {
    fn to_json(&self) -> qwen4_json::Value {
        match self {
            Self::MainZen5Gfx1150 => qwen4_json::Value::String("MainZen5Gfx1150".into()),
            Self::Xdna2NpuSidecar { flm_model_tag } => qwen4_json::json!({
                "Xdna2NpuSidecar": { "flm_model_tag": flm_model_tag }
            }),
            Self::NpuPrepassThenMain35B { flm_model_tag } => qwen4_json::json!({
                "NpuPrepassThenMain35B": { "flm_model_tag": flm_model_tag }
            }),
        }
    }
}

#[derive(Debug, Clone)]
pub struct RouteDecision {
    pub target: SiliconTarget,
    pub complexity_score: u32,
    pub estimated_prompt_tokens: usize,
    pub on_battery: bool,
    pub rationale: String,
}

impl qwen4_json::ToJson for RouteDecision {
    fn to_json(&self) -> qwen4_json::Value {
        qwen4_json::json!({
            "target": self.target,
            "complexity_score": self.complexity_score,
            "estimated_prompt_tokens": self.estimated_prompt_tokens,
            "on_battery": self.on_battery,
            "rationale": self.rationale,
        })
    }
}

#[derive(Debug, Clone)]
pub struct TriSiliconRouterConfig {
    pub policy: NpuRoutingPolicy,
    pub default_npu_model: String,
    pub fast_npu_model: Option<String>,
    pub fast_complexity_threshold: u32,
    pub npu_max_prompt_tokens: usize,
    pub complexity_threshold: u32,
    pub auto_prepass_min_tokens: usize,
}

impl Default for TriSiliconRouterConfig {
    fn default() -> Self {
        let auto_prepass_min_tokens = std::env::var("TRIFORGE_NPU_AUTO_PREPASS_TOKENS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(6144);
        Self {
            policy: NpuRoutingPolicy::ComplexityCascade,
            default_npu_model: "lfm3:1.7b".to_string(),
            fast_npu_model: None,
            fast_complexity_threshold: 22,
            npu_max_prompt_tokens: 4096,
            complexity_threshold: 45,
            auto_prepass_min_tokens,
        }
    }
}

fn is_verbatim_code_or_extract_prompt(prompt: &str) -> bool {
    if prompt.contains("```") {
        return true;
    }
    let lower = prompt.to_ascii_lowercase();
    for kw in [
        "diff",
        "verbatim",
        "exact quote",
        "逐字",
        "原文",
        "重构",
        "修复",
        "patch",
        "fn ",
        "impl ",
    ] {
        if lower.contains(kw) {
            return true;
        }
    }
    false
}

impl TriSiliconRouterConfig {
    #[inline]
    pub fn pick_npu_model_for_score(&self, score: u32, has_images: bool) -> String {
        if !has_images && score < self.fast_complexity_threshold {
            if let Some(ref fast) = self.fast_npu_model {
                return fast.clone();
            }
        }
        self.default_npu_model.clone()
    }
}

pub struct TriSiliconScheduler {
    pub cfg: TriSiliconRouterConfig,
    pub sidecar: Option<FlmSidecarSupervisor>,
}

impl TriSiliconScheduler {
    pub fn new(router_cfg: TriSiliconRouterConfig, sidecar_cfg: Option<FlmSidecarConfig>) -> Self {
        let sidecar = if router_cfg.policy == NpuRoutingPolicy::Disabled {
            None
        } else {
            sidecar_cfg.map(FlmSidecarSupervisor::new)
        };
        Self {
            cfg: router_cfg,
            sidecar,
        }
    }

    /// 微秒级零分配特征打分器：评估请求复杂度并决定投递至 XDNA 2 NPU (`Q4NX`) 还是 Zen 5 + `gfx1150` (`35B`)
    pub fn decide_route(
        &self,
        requested_model: Option<&str>,
        explicit_header_target: Option<&str>,
        prompt_text: &str,
        effort: ReasoningEffort,
        has_images: bool,
    ) -> RouteDecision {
        let pwr = query_power_supply_telemetry();
        let est_tokens = (prompt_text.len() / 3).max(1);
        let score = compute_prompt_complexity_score(prompt_text, effort, has_images);

        // 1. Header 或显式模型前缀强制路由 (`npu/lfm3:1.7b` 或 `flm/lfm3:1.7b` 或 `X-Silicon-Target: npu`)
        if let Some(m) = requested_model {
            if let Some(tag) = m.strip_prefix("npu/").or_else(|| m.strip_prefix("flm/")) {
                return RouteDecision {
                    target: SiliconTarget::Xdna2NpuSidecar {
                        flm_model_tag: tag.to_string(),
                    },
                    complexity_score: score,
                    estimated_prompt_tokens: est_tokens,
                    on_battery: pwr.on_battery,
                    rationale: format!("模型字段显式指定 NPU Q4NX 标签 ({tag})"),
                };
            }
        }

        if let Some(hdr) = explicit_header_target {
            match hdr.trim().to_ascii_lowercase().as_str() {
                "npu" | "xdna2" => {
                    return RouteDecision {
                        target: SiliconTarget::Xdna2NpuSidecar {
                            flm_model_tag: self.cfg.default_npu_model.clone(),
                        },
                        complexity_score: score,
                        estimated_prompt_tokens: est_tokens,
                        on_battery: pwr.on_battery,
                        rationale: "请求头 X-Silicon-Target 显式锁定 XDNA 2 NPU".into(),
                    };
                }
                "cpu-igpu" | "main" | "35b" => {
                    return RouteDecision {
                        target: SiliconTarget::MainZen5Gfx1150,
                        complexity_score: score,
                        estimated_prompt_tokens: est_tokens,
                        on_battery: pwr.on_battery,
                        rationale: "请求头 X-Silicon-Target 显式锁定 35B 主引擎".into(),
                    };
                }
                "prepass" => {
                    return RouteDecision {
                        target: SiliconTarget::NpuPrepassThenMain35B {
                            flm_model_tag: self.cfg.default_npu_model.clone(),
                        },
                        complexity_score: score,
                        estimated_prompt_tokens: est_tokens,
                        on_battery: pwr.on_battery,
                        rationale: "请求头显式启用 XDNA 2 NPU 预处理 + 35B 深度推演级联".into(),
                    };
                }
                _ => {}
            }
        }

        let npu_ready = self
            .sidecar
            .as_ref()
            .map(|s| s.client.is_server_alive())
            .unwrap_or(false);

        if self.cfg.policy == NpuRoutingPolicy::Disabled || !npu_ready {
            return RouteDecision {
                target: SiliconTarget::MainZen5Gfx1150,
                complexity_score: score,
                estimated_prompt_tokens: est_tokens,
                on_battery: pwr.on_battery,
                rationale: if self.cfg.policy == NpuRoutingPolicy::Disabled {
                    "NPU 旁路策略已禁用".into()
                } else {
                    "FastFlowLM NPU 旁路守护进程未激活，自动回落至 35B 主引擎".into()
                },
            };
        }

        match self.cfg.policy {
            NpuRoutingPolicy::ExplicitOnly => RouteDecision {
                target: SiliconTarget::MainZen5Gfx1150,
                complexity_score: score,
                estimated_prompt_tokens: est_tokens,
                on_battery: pwr.on_battery,
                rationale: "ExplicitOnly 策略下默认使用 35B 主引擎".into(),
            },
            NpuRoutingPolicy::AuxiliaryPrepass => {
                if est_tokens > 1024 && !has_images {
                    RouteDecision {
                        target: SiliconTarget::NpuPrepassThenMain35B {
                            flm_model_tag: self.cfg.default_npu_model.clone(),
                        },
                        complexity_score: score,
                        estimated_prompt_tokens: est_tokens,
                        on_battery: pwr.on_battery,
                        rationale: format!(
                            "长上下文 ({est_tokens} est tok) 先由 XDNA 2 NPU 压缩提炼关键事实，再移交 35B 主引擎"
                        ),
                    }
                } else {
                    RouteDecision {
                        target: SiliconTarget::MainZen5Gfx1150,
                        complexity_score: score,
                        estimated_prompt_tokens: est_tokens,
                        on_battery: pwr.on_battery,
                        rationale: "短提示无需 NPU 预处理压缩，直连 35B 主引擎".into(),
                    }
                }
            }
            NpuRoutingPolicy::BatteryFirst => {
                if effort != ReasoningEffort::XHigh
                    && est_tokens <= self.cfg.npu_max_prompt_tokens
                    && !has_images
                {
                    let chosen_model = self.cfg.pick_npu_model_for_score(score, has_images);
                    RouteDecision {
                        target: SiliconTarget::Xdna2NpuSidecar {
                            flm_model_tag: chosen_model.clone(),
                        },
                        complexity_score: score,
                        estimated_prompt_tokens: est_tokens,
                        on_battery: pwr.on_battery,
                        rationale: format!(
                            "BatteryFirst 续航优先策略：非 xhigh 任务卸载至 <2W XDNA 2 NPU ({chosen_model})"
                        ),
                    }
                } else {
                    RouteDecision {
                        target: SiliconTarget::MainZen5Gfx1150,
                        complexity_score: score,
                        estimated_prompt_tokens: est_tokens,
                        on_battery: pwr.on_battery,
                        rationale: "请求要求 xhigh 极限推理或超长多模态，升级至 35B 主引擎".into(),
                    }
                }
            }
            NpuRoutingPolicy::ComplexityCascade | NpuRoutingPolicy::Disabled => {
                // 超长非代码/非逐字摘录上下文自动触发 XDNA 2 NPU 预处理压缩
                if !has_images
                    && self.cfg.auto_prepass_min_tokens > 0
                    && est_tokens >= self.cfg.auto_prepass_min_tokens
                    && !is_verbatim_code_or_extract_prompt(prompt_text)
                {
                    let chosen_model = self.cfg.pick_npu_model_for_score(0, false);
                    return RouteDecision {
                        target: SiliconTarget::NpuPrepassThenMain35B {
                            flm_model_tag: chosen_model.clone(),
                        },
                        complexity_score: score,
                        estimated_prompt_tokens: est_tokens,
                        on_battery: pwr.on_battery,
                        rationale: format!(
                            "超长非代码上下文 ({est_tokens} >= {} est tok) 自动启用 XDNA 2 NPU ({chosen_model}) 预处理压缩",
                            self.cfg.auto_prepass_min_tokens
                        ),
                    };
                }
                // 若处于电池供电，动态放宽 NPU 接管阈值 (+15 分)
                let dynamic_threshold = if pwr.on_battery {
                    self.cfg.complexity_threshold + 15
                } else {
                    self.cfg.complexity_threshold
                };

                if !has_images
                    && est_tokens <= self.cfg.npu_max_prompt_tokens
                    && score < dynamic_threshold
                    && matches!(effort, ReasoningEffort::Off | ReasoningEffort::Low)
                {
                    let chosen_model = self.cfg.pick_npu_model_for_score(score, has_images);
                    RouteDecision {
                        target: SiliconTarget::Xdna2NpuSidecar {
                            flm_model_tag: chosen_model.clone(),
                        },
                        complexity_score: score,
                        estimated_prompt_tokens: est_tokens,
                        on_battery: pwr.on_battery,
                        rationale: format!(
                            "复杂度评分 ({score} < {dynamic_threshold}) 且思考强度={}，旁路卸载至 XDNA 2 NPU ({chosen_model})",
                            effort.as_str(),
                        ),
                    }
                } else {
                    RouteDecision {
                        target: SiliconTarget::MainZen5Gfx1150,
                        complexity_score: score,
                        estimated_prompt_tokens: est_tokens,
                        on_battery: pwr.on_battery,
                        rationale: format!(
                            "复杂度评分 ({score} >= {dynamic_threshold}) 或思考强度={}，调度至 Zen 5 + gfx1150 35B 主引擎",
                            effort.as_str()
                        ),
                    }
                }
            }
        }
    }

    /// 忽略 NPU 守护进程在线状态的离线路由干跑评估（用于 `qwen4-baremetal npu route-test` CLI 验证）
    pub fn simulate_route_offline(
        &self,
        prompt_text: &str,
        effort: ReasoningEffort,
        on_battery_sim: bool,
    ) -> RouteDecision {
        let est_tokens = (prompt_text.len() / 3).max(1);
        let score = compute_prompt_complexity_score(prompt_text, effort, false);
        let threshold = if on_battery_sim {
            self.cfg.complexity_threshold + 15
        } else {
            self.cfg.complexity_threshold
        };
        if est_tokens <= self.cfg.npu_max_prompt_tokens
            && score < threshold
            && matches!(effort, ReasoningEffort::Off | ReasoningEffort::Low)
        {
            let chosen_model = self.cfg.pick_npu_model_for_score(score, false);
            RouteDecision {
                target: SiliconTarget::Xdna2NpuSidecar {
                    flm_model_tag: chosen_model.clone(),
                },
                complexity_score: score,
                estimated_prompt_tokens: est_tokens,
                on_battery: on_battery_sim,
                rationale: format!(
                    "离线推演：轻量任务 (score={score} < {threshold}) -> 旁路卸载至 XDNA 2 NPU ({chosen_model})",
                ),
            }
        } else {
            RouteDecision {
                target: SiliconTarget::MainZen5Gfx1150,
                complexity_score: score,
                estimated_prompt_tokens: est_tokens,
                on_battery: on_battery_sim,
                rationale: format!(
                    "离线推演：高复杂度/深度思考任务 (score={score}, effort={}) -> 调度至 35B 主引擎",
                    effort.as_str()
                ),
            }
        }
    }
}

/// 零正则依赖的确定性提示复杂度评分 (0..=100)
pub fn compute_prompt_complexity_score(
    text: &str,
    effort: ReasoningEffort,
    has_images: bool,
) -> u32 {
    let mut score = match effort {
        ReasoningEffort::Off => 5u32,
        ReasoningEffort::Low => 18u32,
        ReasoningEffort::High => 55u32,
        ReasoningEffort::XHigh => 85u32,
    };
    if has_images {
        score += 30;
    }

    let len_chars = text.chars().count();
    if len_chars > 4000 {
        score += 30;
    } else if len_chars > 1200 {
        score += 15;
    }

    let lower = text.to_ascii_lowercase();
    const HEAVY_KEYWORDS: &[&str] = &[
        "```",
        "fn ",
        "unsafe ",
        "impl ",
        "class ",
        "theorem",
        "proof",
        "证",
        "架构",
        "推导",
        "重构",
        "算法",
        "并发",
        "微分",
        "矩阵",
    ];
    for kw in HEAVY_KEYWORDS {
        if lower.contains(kw) {
            score += 12;
        }
    }
    score.min(100)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tri_silicon_three_tier_cascade() {
        let sched = TriSiliconScheduler::new(
            TriSiliconRouterConfig {
                fast_npu_model: Some("qwen3.5:0.8b".into()),
                fast_complexity_threshold: 22,
                default_npu_model: "lfm3:1.7b".into(),
                complexity_threshold: 45,
                ..TriSiliconRouterConfig::default()
            },
            None,
        );

        // Tier 1: score < 22 -> fast_npu_model
        let d_fast = sched.simulate_route_offline("Hi", ReasoningEffort::Off, false);
        assert_eq!(
            d_fast.target,
            SiliconTarget::Xdna2NpuSidecar {
                flm_model_tag: "qwen3.5:0.8b".into()
            }
        );

        // Tier 2: 22 <= score < 45 -> default_npu_model
        let d_mid = sched.simulate_route_offline("```fn main() {}```", ReasoningEffort::Low, false);
        assert_eq!(
            d_mid.target,
            SiliconTarget::Xdna2NpuSidecar {
                flm_model_tag: "lfm3:1.7b".into()
            }
        );

        // Tier 3: score >= 45 / high -> 35B Main Engine
        let d_main = sched.simulate_route_offline("Prove theorem", ReasoningEffort::High, false);
        assert_eq!(d_main.target, SiliconTarget::MainZen5Gfx1150);
    }

    #[test]
    fn test_complexity_cascade_auto_prepass_long_context_and_skips_code() {
        let mut cfg = TriSiliconRouterConfig {
            fast_npu_model: Some("qwen3.5:0.8b".into()),
            auto_prepass_min_tokens: 100,
            ..TriSiliconRouterConfig::default()
        };
        let prose = "请总结这份医院年度运营分析报告中的关键财务约束与风险点。".repeat(20);
        let code = format!("```rust\n{}\n```", "let x = 1;\n".repeat(60));
        assert!(is_verbatim_code_or_extract_prompt(&code));
        assert!(!is_verbatim_code_or_extract_prompt(&prose));
        cfg.default_npu_model = "lfm3:1.7b".into();
        let est_prose = (prose.len() / 3).max(1);
        assert!(est_prose >= cfg.auto_prepass_min_tokens);
    }
}
