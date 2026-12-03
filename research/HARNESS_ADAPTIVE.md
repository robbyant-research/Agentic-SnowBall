# 动作与感知 harness 候选 r5

当前为独立候选实现，401 项可运行离线回归已通过，Claude 最终外部复核及用户追加的两位独立 agent 核查均已收口；原 r2 实验仍暂停，尚未部署或恢复。离线验证不证明操作成功率、整题 token 或墙钟收益。

## 用户确认的边界

1. 常规控制 tick 只采集公开机器人本体，完整 RGB 保留在观察边界、异常与过程证据点。
2. 每阶段结束后台保存完整 RGB，不增加主模型调用。
3. 正常视觉检查点保留缓存尾段，主模型看过新观测后选择复用、重编或短动作；不自动继续。
4. 原单次动作时长上限约束每个主模型观察之间的连续执行区间，完整多检查点计划可更长；阶段数与完整预览大小另行约束。

## 已实现

**短动作。** 保留 `move_eef` 的默认目标、姿态、重采样和夹爪语义；可通过 `execute_max_s` 执行前缀后获得真实反馈。无需强制预览。固定 solver 返回下，四种 r4 短动作与 r5 编译命令逐字节相同；不是跨全部 solver/物理结果等价证明。

**多阶段。** `plan_motion` 编译 1–4 个有序阶段，段内可双臂同步，支持 arm `speed_scale`、到达容差、独立两指位移区间和 `observe_after`。沿用原 SDK weighted-Linf 重采样、float32 命令、arm-then-jaw 调度。下一段用显式 nominal 起点；非首段先包含上一末命令锚点，该命令计入时长、guard、预览和哈希。闭合后可连续试抬再观察，不按夹爪事件次数截断。

预览来自实际缓存命令的公开 URDF/mount FK：起点与最多五个路径样本、姿态、位置/角度行程、弦偏离、末命令对目标残差、关节行程、夹爪事件和 body guard。末命令已超声明容差则编译期拒绝。完整预览 JSON 上限 24 KiB，过大时完整拒绝，不截断条件或签发新句柄。时长按 actor 观察区间累计，后台阶段留图不会重置预算。

**执行与尾段复用。** `execute_plan` 初次使用 preview 的 `plan_id`，以后把最新 `next_execution_handle` 原样放入该参数。稳定 `plan_id` 记录计划来源，每个执行句柄单用。缓存包含动作、action metadata、频率与 chunk metadata 指纹。准入后不重规划，不重放已执行阶段。

到正常检查点，只有完整阶段通过数值检查、真实 RGB 获取成功，才产生随机 continuation handle。新观测的实际相机/ROI 清单随模型响应记录为送达，此后才允许批准。状态绑定 run owner、物理 epoch、float32 本体 q、依赖、确认夹爪和确认命令；到达文本 `_last_targets`、只读感知和记忆查询不使它失效。尾段首锚点须逐值匹配最后确认的四通道命令，且距实测不超过原关节单步预算与舍入 epsilon。准入及阶段之间检查实际 body path、到达及声明的指距；partial、unknown、STOP、门槛不符均废弃可执行尾段。

`attachment:` 是有当前视觉来源的工具绑定版本，不是普通查询状态，也不是规划器的附着碰撞物。阶段前比较全部依赖；阶段后只允许由本阶段最后实际确认的张爪命令产生的旧绑定失效，更新值必须准确对应本回执。其他绑定或配置变化均中止尾段。张爪后的绑定为 unknown，不能据此声称已释放。该纯函数在 execution kernel 中，与实际失效操作共享并纳入执行版本指纹。原 SDK 的预先夹爪目标在成功、拒绝和异常分支均用 finally 恢复；只有已确认执行能锁存夹爪目标。

最后的通道核查确认：action 的开度与 observation 的 actuator channel 都是同方向归一化数值；actual two-finger joints 另存为米。SDK 先把 normalized 映射为米并限速，观测再反变换。原严格 float64 大于判断会把某些中间开度保持误判为张爪；已按实际 float32 命令精度比较两侧，修复前失败日志保留。有效绑定下缺失、非有限或形状不符的命令/读回会明确失败，生产 execute_chunk 在任何动作前检查并封存零动作失败回执；命令侧按 SDK 的 [0,1] 裁剪比较。测试直接执行原 SDK 的转换及 MetaControl 源码，涵盖正负 sign 与中间开度，并将绑定测试改为经过生产 execute_chunk。`JAW_CHANNEL_AUDIT.json` 对 task23 的 48 个非零回执、task16 的 21 个回执公开命令核查无非请求张爪；task23 无闭合后的开口转换，正例来自已有 task16 两次明确开口，不虚构 task23 正例。

**感知。** `inspect_rgb` 支持当前相机全图、ROI+场景缩略图、与本题较早实际观测配对，以及 actor 标注像素之间的算术关系。选择性自然反馈替代默认全图；默认未选时仍给全部全分辨率相机。异常、部分执行及无效可选变换恢复全图；源图完整性错误仍硬失败。原始 JPEG、派生图各自保留 sha、相机、观测和像素范围，编解码只走 XPolicyLab shared helper。固定 ROI 不追踪移动目标，覆盖不确定时用全图或仅指定相机。纹理 flow 只做后台影子诊断，不交给 actor，也不作为持有/滑移门槛。新动作/ROI 内核不要求深度；RGB-only 不增加深度、分割模型、相机标定、自动换视角或物体/contact/evaluator 通道。既有 rgbd_calibrated 配置仍保留自身的同步深度和 inspect_surface 工具，不能把它描述成完全不用 depth。

**采样与失败证据。** tick 的 `execution_frame.images={}` 并明确为 proprioception-only；读取原 `ObsManager` 相同的机器人通道，区分归一化 actuator reading 与真实两指关节位移。完整阶段前后仍有 RGB，保留 before/receipt/post 学习证据。异常先封存已知/未知命令回执，再尝试一次当前 full RGB；不会重发动作或追加模型请求。相机也故障时只能记录 missing；非有限本体值记 unknown/null，不能编造姿态或声称保证有图。

**经验适配。** 沿用 E/C/K 与整题候选，没有新知识层级。常规摘要保留阶段显式 speed_scale 及来源；缺失、旧回执、短动作或无效声明保持未知，不补默认1，也不把倍率当作实测速度。receipt `action_digest` 增加 execution_strategy、边界、nominal 来源、原始 proposal、实际 `approved_after` 与送达视图；后台留图不等于 actor 已看过。只允许声明实际完整提供过的 K/C，selected 导航不算采用。管理模型据 witnessed responses 总结可复用的执行长度、观察条件和反例；采用声明不证明适用性、因果节省或最优长度。新 execution pin 保留为新版本，不改写/映射旧 K 的依赖。

## 证据与讨论

- `OFFLINE_TESTS.log`：401 项可运行 portable 回归通过，包括同窗口/检查点数值门槛一致、实际传输图清单、只读查询保留尾段、带新绑定解释的查询拒绝尾段、已确认张爪允许撤离、意外绑定变化中止、原生通道转换和规划失败状态恢复。
- 其中两项配置测试包含 48 组合法编译子例：10/25/50 Hz × RGB-only/RGB-D × 两档 speed_scale × 单/双臂 × 两档关节预算；检查动作步幅、夹爪保持与工具接口。它们使用离线 planner double，不代表 48 次物理运行，也不证明任意机器人或任意配置可用。
- 另有 7 个旧事故复现/历史快照用例依赖本机不存在的 20261019/23 文件，探索运行报缺失后保留 `BROADER_LEGACY_FIXTURES_UNAVAILABLE.log`；没有下载旧经验或将它们计为通过。可运行的 17 项 physical-memory 合约测试已纳入以上 401 项。
- `GOLDEN_COMMANDS.json`：四种固定 solver fixture 的 r4/r5 控制数组、dtype 和 action metadata 相同。
- golden 分析脚本早期的 numeric-config 示例用 LIKE 匹配，误将含 T23 时间戳的 task16 配置当成 task23；已改为精确 run 等值并重算示例 pin。动作四 fixture、FK 和公开输入审计本身未受影响；这是分析脚本来源选择纠正，不是控制实现变更。
- `FK_AND_JAW_PUBLIC_RESULT.json`：990 个历史公开 q/EEF 样本，FK 最大误差 0.155 mm / 0.01735°；50 个末命令对目标的最大位置残差 4.57 mm。只用公开本体/命令，无新物理或模型实验。
- `SAMPLING_SOURCE_AUDIT.json`：原采图 fence 与控制侧写入的源码链。`EvalEnv.step` 用 `sim_step(render=False)`；full RGB 仍先等 zero-delay dispatcher 新帧，再读 annotator，并断言物理时钟不变。
- `USER_DESIGN_DECISIONS.json`：四项明确用户选择。
- Astra：旧项目线程完成初步诊断和首轮源码复核；因历史增长，最终复核用有记录的短交接新上下文，保持 GPT-6-astra/xhigh。只读，不把模型同意当验证。
- Claude Opus 5.5/xhigh：完成多轮设计与证据往返。撤回 jaw 次数限制、固定 settle、整计划须满足隐藏剩余步数等建议。用户选择 cursor 后，按该约束收敛 I1–I6；后续要求核查 reward 输入和渲染时序，实际 GPU 效果仍待测。最终审核发现依赖比较过宽与失败分支夹爪状态恢复问题，均已修复并加回归；最后复核输入与公开回复保留在本目录、`../claude_harness_final_review` 和 `../claude_harness_channel_closure`；最终公开结论见 `CLAUDE_FINAL_AUDIT.md`，确认 B1/B2/B3、R1/R2 关闭。
- Auriga 仅借鉴 cached commands、明确 evidence boundary 和批准链原则，没有复制或导入其实现；公开参考版本在 `auriga_refs/SOURCES.json`。

## 用户追加的两个独立 agent 核查

- 感知 agent 核对采样、RGB/ROI/前后帧、实际送达和 E/C/K 见证，未发现新的越权感知。发现一项 P2：inspect 源图 SHA 失败会变成 actor repair，解码失败还可能被自然反馈当成可选回退。根 agent 增加共用来源读取/校验/解码 helper，来源故障统一 RuntimeError，参数和可选变换错误仍可修复；新增生产分支用例。该 agent 重跑8项相关测试并确认关闭。
- 动作/经验 agent 独立核对两模式、预览缓存、尾段、窗口预算、binding 和采用来源，无新增执行安全阻断。发现一项 P2：普通动作摘要丢掉阶段 speed_scale，管理器可能要追读才能总结速度与反馈关系。根 agent 仅加有界显式值及来源，保留历史未知；增加无默认、无短动作混用、长无效文本不扩张摘要的回归，该 agent 确认关闭。
- Claude 最终审核对应399项通过的快照；上述两处非阻断修复发生在其后，经对应独立 agent 复核和最终401项回归。没有把后续代码说成逐行经过同一份 Claude 审核。具体快照、差异与关闭证据见 `FINAL_REVIEW.json` 和 `PARALLEL_AGENT_REVIEW.md`。

## 成本与尚未验证的部分

设计的第一性原理是：仅当新证据可能改变下一段命令时才需要主模型介入；执行阶段变多不等于信息需求变多。短动作默认到下一个有意义的决策点，多阶段仅把当前主要可能结果下均适合继续的片段连续执行。阶段后台留图是经验见证，不等于要唤起 actor。编译期 nominal 也不是未来实测观测。

一份含 w 个执行区间的计划，基础上需要 1 次编译请求和 w 次批准；两阶段单区间与两次短动作可能调用数相同。收益取决于可合并的阶段数、实际边界、可复用尾段和失败恢复，而非接口名称。预览、批准、后台检查、浪费尾段及回退均计入整题成本。

对历史 RGB 输入的公开审计见 `DECISION_FRAME_AUDIT.json`：37、53 等重解释发生在相关末图已送达后，39 涉及槌头底部的功能部位理解。不能解释成缺失下落图，也不能把 4.57 mm 名义目标残差解释成接触变形。Astra 最初建议新增历史 stage 图自然交付；经这些反例与 Claude 的反驳，撤回了“现在就做”的优先级。当前先使用现有 camera/ROI/compare_to，将观察腕前置并让 boundary_reason 表达需要判别的具体问题。只有重复出现必须联合两时刻图像，或现有边界反复造成可证明的额外取图/重编成本时，才重新比较最窄扩展。`ASTRA_DESIGN_CONVERGENCE.md` 记录这次实质改判。

经验累积的通路是：实际 before/receipt/post → 有条件案例 → 可反驳的 K → 检索后改变视角、长度、容差或边界 → 用新反馈检验。没有新增每步管理调用、自动放宽保护、按成功次数升级动作长度或未经验证的在线检索权重。自动检索复用 r4 的版本/来源限定索引；10 万 C/1 万 K 的存储检索压力验证见 `../memory_growth_optimization/REPORT.md`。该验证发现 provenance SQL 仍是瓶颈，不能写成查询延迟已下降，也不能保证库越大就越省 token。

整题成本继续统计 primary、manager、检索和终局的真实 native usage，包括失败、修复、预览、批准与恢复；cached/reasoning 子项不重复相加。新增 host 时延诊断只是部分区间，完整耗时看 report.wall_seconds。fake actor 流程确认初次两回合预览/批准、检查点后一回合复用；没有声称实际 LLM 的 token、成功率或总延迟改善。

采样变稀使 native MP4 也变为稀疏帧，固定 FPS 不再表示控制时间；必须按源 trace 时间定位。固定奖励 parser 没有直接读取 camera/obs 缓冲，动态任务 callable 未作形式证明。真实 sparse capture 的 GPU freshness、接触/滑移、阶段内有限跟踪滞后及多阶段恢复能力仍需实跑验证。有限跟踪误差目前主要记录，异常/unknown 本体及时终止，声明到达容差在阶段末检查；不存在任意异常的全面自动识别承诺。冻结物理时钟约束适用于当前同步仿真，不支持直接泛化到异步或真实机器人。

`delivered` 仅证明某些图像曾经通过成功输入送达，不证明 native 上下文压缩后仍保留，也不证明理解正确；首次图像送达尝试与实际批准尝试分别记录。接触受阻造成实测与缓存锚点偏离时，会拒绝尾段；这可能增加重编，不能通过放宽单步限制或旧图绕过。恢复方式是依据当前实测状态重新规划或短动作。

后续物理评估应固定 task/layout/seed、同一初始经验快照、模型和总预算，分离对比库写入，保持 evaluator 只在公共终局整理之后提供结果。比较成功率/恢复、整题 token 和墙钟，同时单列执行收益、预览/检查/浪费尾段/恢复开销；额外读出接触边界尾段存活率、取图新鲜度、经验是否实际改变视角/执行边界，以及送达到批准期间可见的上下文变化。不能把原暂停题的未知部分重跑为新试验，也不能热替换其已冻结 harness。当前没有自动启动这项物理评估。

## 位置

候选代码由实验的冻结清单指定工作区和源文件版本。
父 r4 与原 r2/r3 均保留。`FINAL_PRESERVATION_CHECK.json` 记录 active 3774 文件、父源码和暂停进程组验证；原实验仍停在 23，primary=57、manager=35，无新实验调用。
