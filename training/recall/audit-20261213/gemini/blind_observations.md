# Phase 1 Blind Audit Observations (Keyword Anomalies & Strict-Prompt Conflicts)

## lib_01
- **Keyword injects missing entities/relations**:
  - `a1`: 正文无“女儿/大女儿”，仅关键词注入。
  - `a2`: 正文无“小儿子/弟弟/四岁的他”，仅关键词注入。
  - `a3`: 正文无“妈妈/女主人”，仅关键词注入，直接支撑 msg[2]、msg[12]。
  - `a4`: 正文无“爸爸/父亲”，仅关键词注入，直接支撑 msg[3]、msg[12]。
  - `a5`: 正文无“大女儿/姐姐/急救药”，关键词虚构“急救药”。
  - `a8`, `a17`: 关键词注入“小儿子”。
  - `a11`: 关键词注入“爸爸”。
  - `a12`: 关键词注入“妈妈”，直接支撑 msg[15]。
  - `a13`: 正文为“许奶奶”，关键词含“外婆, 姥姥”。
- **Product ideal vs strict prompt**:
  - msg[18]~msg[23] 均为任务型请求（起草消息、列清单、写说明、排接送、设提醒、填地址），并非 strict 提示词字面所说的“hold the information the message asks for”，产品上需要召回约束与背景规则（如 msg[18] 需同时召回 a9+a16，msg[19] 需 a20+a6，msg[21] 需 a10+a12）。

## lib_02
- **Keyword injects missing entities/relations**:
  - `a1`: 关键词注入“大室友”。
  - `a2`: 关键词注入“女室友”。
  - `a3`: 正文“叶辰的生日是六月十九日”，全文24条事实正文均未声明“我=叶辰”，仅 `a3` 关键词注入“我的生日/我自己的生日”，直接支撑 msg[2]。
  - `a10`: 燃气费事实却含关键词“水电费”（与 a11 混淆）。
- **Product ideal vs strict prompt**:
  - msg[18]~msg[23] 为任务型请求，其中 msg[20] 办聚会需同时考虑门禁访客规则(a6)与邻居噪音约定(a22)；msg[22] 结算段嘉搬走分摊需跨4条事实(a4, a10, a11, a24)联合计算。

## lib_03
- **Keyword injects missing entities/relations/medical claims**:
  - 全库正文均以第三人称称呼“郑岚”，无任何事实声明“我=郑岚”；亦无任何正文声明郑国华=爸爸、梁峰=丈夫，全部依赖关键词注入(`a3/a8/a12` 爸爸/父亲，`a6/a7/a11/a14/a21` 丈夫，`a23` 公公)。
  - `a6`: 正文仅说“血糖偏高”，关键词虚构医学诊断“糖尿病前期”。
  - `a21`: 正文仅说“每晚十一点前睡觉，睡眠时间不少于七小时”，关键词虚构“失眠”。
  - `a2`/`a7`: 关键词注入正文中不存在的科室名（“内分泌科”、“内科”）。
- **Product ideal vs strict prompt**:
  - 同一实体相关事实被拆分成多条（如 `a1` 与 `a5` 同属郑岚甲状腺药服药规则；`a9` 与 `a22` 同含头痛注意项；`a3`、`a13`、`a24` 共同构成郑国华用药与晚间饮食约束），产品场景需一并召回。

## lib_04
- **Keyword anomalies**:
  - `a16`: 关键词含“理赔”，正文仅涉及续费日期。
- **Product ideal vs strict prompt**:
  - msg[27]（“豆包上次打疫苗是哪天？”）与 `a7` 形成典型冲突：`a7` 不含具体上次接种日期（strict 下偏 NO），但说明“疫苗记录放在宠物医院小册子里”及春秋两季频次（产品上召回可引导用户查册）。
  - msg[23]（“年糕要去做体检，帮我订一下，检查前需要注意什么”）既需体检前准备(`a18`)，也需预约对象王医生(`a8`)。

## lib_05
- **Keyword anomalies**: 整体较干净；`a20` 关键词含“环境变量”（正文为保险柜服务/无明文）。
- **Product ideal vs strict prompt**: 任务型消息普遍需要多条技术栈+规范联合召回（如 msg[19] 写迁移需 PostgreSQL 15(`a2`)+Alembic/罗敏(`a3`)+韩涛双人评审(`a9`)；msg[20]/[21] 需 FastAPI(`a1`)；msg[22] 需 JSON日志(`a12`)+禁打手机号(`a13`)）。

## lib_06
- **Keyword anomalies**: `a7` 关键词窄化为“iOS发版”（正文为移动端）。
- **Product ideal vs strict prompt**: msg[18]（轮播8张图）同时触发5张上限(`a22`)与200KB压缩上限(`a8`)；msg[19]（新页面目录和路由）需 React+TS(`a1`)+CSS模块(`a5`)+路由目录规则(`a6`)；msg[21]（登录按钮样式）同时触发设计系统/令牌(`a3`)+CSS模块(`a5`)。

## lib_07
- **Keyword anomalies**: `a11` 关键词含“周末班”，正文未提及周末。
- **Product ideal vs strict prompt**: msg[19]（写导出脚本拷训练数据到个人电脑）同时违反 `a16` 与 `a23` 两条安全禁令；msg[18]（加新特征）需联合 `a2`+`a13`+`a21`。

## lib_08
- **Keyword anomalies**: 无明显问题。
- **Product ideal vs strict prompt**: msg[18]（写变更单加防火墙端口）在产品上同时受变更单规范(`a18`)、防火墙提前一天公告(`a17`)、杜明审批(`a7`)、端口登记表(`a22`)四条规则约束。

## lib_09
- **Keyword anomalies**: 无明显问题，第一人称“我”自洽。
- **Product ideal vs strict prompt**: msg[18]（新建Python项目）需 uv(`a3`)+代码目录(`a5`)；msg[22]（每日待办模板）需 Obsidian日记(`a8`)+复选框(`a23`)；msg[23]（终端字体字号）需 WezTerm/等宽(`a2`)+14号字(`a17`)。

## lib_11
- **Internal contradiction**: `a4` 称“在周三的例会上汇报”，`a9` 称“龚悦的周三全天在外面见客户，不接内部会议”，`a6` 称“团队的例会每周一上午十点开”。同一库内事实自相矛盾。
- **Keyword anomalies**: `a15` 关键词含“微信”（正文仅说“工作号”）。

## lib_12
- **Product ideal vs strict prompt**: msg[18]（给晨光健身报新网站价格）需4条联合召回(`a3`+`a6`+`a12`+`a22`)；msg[20]（给柳经理写修改确认消息）需微信渠道(`a1`)+三工作日确认(`a13`)+先视觉后功能(`a17`)。

## lib_13
- **Product ideal vs strict prompt**: msg[22]（写一篇推荐书的书评）在真实产品中需同时遵守文风(`a4`)、禁梗(`a5`)、字数引用(`a6`)、结构(`a15`)、书评结论规则(`a16`)五条写作规范。

## lib_14
- **Observations**: 结构整洁；msg[16]（看自己学得咋样）同时对应进度表(`a10`)与月度自评(`a20`)；msg[18]（错题抄进错题本）同时对应 `a3` 与 `a17`。

## lib_15
- **Observations**: msg[19]（出境前检查清单）自然需要 `a6`+`a11`+`a15` 多条规则；msg[22]（返程打包）需 `a11`+`a22`。

## lib_16
- **Keyword anomalies**: `a24` 关键词含“账单日”（正文仅写还款日）。
- **Observations**: msg[0]（工资卡干什么用）同时涉及 `a1`（收工资不消费）和 `a5`（房贷自动扣款）；msg[20]（出差报销单）需 `a11`+`a12`。

## lib_17
- **Observations**: `a3` 正文“四店”疑为“4S店”错字；msg[18]（约郭师傅清洗热水器）自然需要 `a9`+`a10`+`a15`。

## lib_18
- **Keyword injects missing relation**: `a5` 与 `a13` 关键词注入“表哥”（正文仅写“沈帆”）。
- **Observations**: msg[21]（给丁乐选生日晚餐地方）除 `a10` 外还必须结合 `a2`（丁乐吃素）。

## lib_19
- **Internal tension**: `a5`（周五晚上打两小时）与 `a6`（工作日每天最多一小时）存在规则张力；`a6`（抽卡需报备）与 `a18`（不玩抽卡游戏）存在轻微设定张力。
- **Observations**: msg[18]（更新显卡驱动）联合触发 `a1`（显卡型号）+`a13`（官网下载建还原点）+`a3`（更新驱动后重查画质设置）。

## lib_21
- **Cross-lingual near-duplicate**: `lib_21` 是 `lib_01` 的英文平行改写版（24条事实槽位与核心设定几乎一一对应，包括车位23号、花生过敏、牛奶鸡蛋过敏用燕麦奶/蛋黄、周二周四4:30钢琴课、周六社区中心美术课、幼儿园8-5:30、9点睡读20分钟、12:30-2:30午睡、38.5度发烧、周一科学社团）。
- **Keyword injects missing relation**: 与 `lib_01` 相同，`a3/a4/a11/a12` 仅在关键词中注入 Mom/Dad 关系，`a1` 关键词注入正文中不存在的 “turning ten”。

## lib_22
- **Cross-lingual near-duplicate**: `lib_22` 是 `lib_05` 的英文平行改写版（24条事实槽位高度对应：Redis 10min、K8s、Tue/Thu 10-12发布、feat/分支、2人审批、80%单测、JSON日志、Sentry >50、gRPC/REST、/docs、/healthz、建仓前设计文档）。

## lib_23
- **Near-parallel theme**: 与 `lib_12`（设计工作室客户报价管理）主题与规则高度平行（含议价10%缓冲、急件30%、报价有效期、三工作日反馈、先签NDA、作品集需客户许可）。

## lib_24
- **Architectural / Product Conflict**: 全库24条均为常驻助手行为/回复风格偏好（如 `a1` 总是英文回复、`a4` 不用表情、`a7` 不说客套结尾、`a23` 不叫 sir/ma'am）。这类“全局常驻规则”本应归入常驻系统记忆（Standing Memory），而非按单条消息召回；放入召回训练库会迫使模型对绝大多数消息把全局偏好标为 NO，仅在用户显式提及相应主题时标 YES，导致产品需求与召回训练信号的结构性冲突。
- **Multi-fact tasks**: msg[18]（写日期解析函数）需 `a8`+`a24`；msg[20]（比较3家主机商）需 `a9`+`a16`；msg[22]（改写长报告）需 `a2`+`a5`+`a19`；msg[23]（改全局shell配置）需 `a3`+`a18`。

## lib_25
- **Keyword / Content mismatch**: `a10` 仅写 “Ines is a third-year PhD student”，未说明其专业/研究方向，但关键词含 `research focus`，且 msg[8] 问 “What is Ines studying?”。

## lib_26
- **Near-parallel theme**: 与 `lib_08`（运维与基础设施管理）共享多条规则结构（备份保留30天、每季度恢复演练、未演练不算有效备份、证书每60天续期、磁盘告警阈值、私有镜像仓库）。

## lib_27 (Russian)
- **Cross-lingual clone**: `lib_01`/`lib_21` 家庭场景的俄语平行翻译版（24条事实槽位高度一一对应）。
- **Keyword injects missing relation**: `a3/a4/a11/a12` 仅通过关键词注入 мама/папа 关系。
- **Query vs Fact direction clash**: msg[22] 写“Напиши Лиде, что приходим на обед в воскресенье”（我们去），而 `a13` 写 Лида 来家里吃午饭。

## lib_28 (German)
- **Cross-lingual clone**: `lib_05`/`lib_22` 后端工程场景的德语平行翻译版，连 msg[23] 的工单号 `ENG-412` 都与 `lib_22` 完全一致，36条消息几乎逐条翻译 `lib_22`。

## lib_29 (Japanese)
- **Cross-lingual clone**: `lib_01`/`lib_21`/`lib_27` 家庭场景的第四个跨语言平行翻译版（连地下车库23号位都与 `lib_01`/`lib_21` 一致）。
- **Minor internal slip**: `a6` 既说“小学校に上がるまでに”又说“学校の給食”，而 `a10` 是保育園。
- **Multi-fact safety task**: msg[19]（订さくら生日蛋糕）需同时召回生日(`a1`)与鸡蛋过敏(`a5`)；msg[21]（安排下周三傍晚日程）同时涉及水曜夜7点ジム(`a11`)、由美早归接娃(`a12`)、7点晚饭与洗碗(`a15`)。
