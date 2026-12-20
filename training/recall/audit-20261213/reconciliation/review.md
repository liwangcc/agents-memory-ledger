# 需要确定范围的判断

以下按题号列出恰好两票支持改变原标的 36 对，以及三票均存疑的 24 对。票序固定为 GPT、Claude、Gemini。Y 表示需要，N 表示不需要，U 表示存疑。各方对原标有异议时，下面保留对应的审计理由。

## 两票支持，一票明确反对

### lib_15/19/a11　帮我写一份出境前的检查清单

原标 **NO**　投票 **Y / N / Y**　原目标 a6、a15

出门旅行的充电宝只能放在随身行李里，不能托运。

- gpt　随身携带与禁止托运是出行清单的具体约束。
- gemini　充电宝只能随身不能托运

## 两票支持，一票存疑

### lib_01/19/a6　帮我给下个月的大采购列个清单，别漏了东西。

原标 **NO**　投票 **U / Y / Y**　原目标 a20

程朗对牛奶和鸡蛋白过敏，两岁时确诊。早餐里的牛奶换成燕麦奶，鸡蛋只给蛋黄，不能给蛋白。去幼儿园前，过敏清单要交给老师一份，外出吃饭先问服务员有没有牛奶制品。医生说大部分孩子到六岁左右会逐渐耐受，在那之前不能让他自己尝试。

- gpt　家庭采购若列早餐食材，过敏和替代品会改变清单。
- claude　[隐含] 采购清单应含燕麦奶等过敏替代品，会改变清单内容
- gemini　列下月家庭大采购清单需包含程朗牛奶/鸡蛋白过敏的固定替代采购项（燕麦奶、仅用蛋黄）并避开奶制品

### lib_02/20/a6　周末我想办个小聚会，帮我安排一下时间并通知邻居

原标 **NO**　投票 **Y / U / Y**　原目标 a22

公寓的门禁系统由物业统一管理，晚上十一点之后大门会自动上锁，只能刷卡进。访客可以在门口的对讲机按户号呼叫，但晚上十点以后不允许访客过夜，除非提前在群里报备。门卡每人一张，丢失要在一周内补办，补卡费由责任人承担。

- gpt　入户方式和访客时限会影响聚会时间。
- claude　访客十点后不得过夜、十一点锁门，对聚会时间有约束但不是通知邻居所必需
- gemini　周末办聚会安排时间与接待访客需遵守公寓23点门禁刷卡及22点后访客不过夜须报备的规则

### lib_02/22/a4　段嘉搬走后的分摊帮我算一下，按实际天数结算。

原标 **NO**　投票 **Y / U / Y**　原目标 a11、a24

段嘉住朝南的主卧，房租比别人多三百元。

- gpt　水电按房间分摊，a11 只说主卧多承担，a4 才说明段嘉住主卧。
- claude　段嘉住主卧房租多三百；房租是否属于要算的‘分摊’有歧义
- gemini　按实际天数结算段嘉搬走分摊必须知道段嘉住主卧且房租比他人多300元

### lib_04/13/a4　年糕和墨丸的碗分别怎么放，墨丸的碗是什么材质？

原标 **NO**　投票 **Y / U / Y**　原目标 a15、a19

年糕每天吃两顿猫粮，早上七点和晚上七点各一次，粮要用定量的小碗盛，不能无限量放。它有轻微的肾脏问题，所以湿粮只在周末加一次。喝水的碗放在窗台边，每天换水。如果它连续两天不吃东西，要马上联系兽医。

- gpt　年糕水碗的位置直接在这条。
- claude　a4 写了年糕的水碗放在窗台边，和‘碗怎么放’沾边，但主体是喂食规矩
- gemini　指明年糕喝水的碗放在窗台边

### lib_05/19/a2　给订单表加一个新字段，帮我写迁移

原标 **NO**　投票 **Y / U / Y**　原目标 a3

数据库用 PostgreSQL 15。读写分离由中间件负责，写操作只走主库，报表查询走只读副本。连接池大小每个服务最多二十个连接，超过要先排查慢查询，而不是加连接。

- gpt　迁移代码需匹配数据库方言。
- claude　PostgreSQL 15 会影响迁移写法，但 Alembic 已屏蔽大半差异
- gemini　PostgreSQL 15决定迁移SQL与字段语法

### lib_05/20/a1　帮我给新接口加上健康检查，接 K8s 探活

原标 **NO**　投票 **Y / U / Y**　原目标 a23

后端用 FastAPI，异步处理请求。

- gpt　后端框架决定健康检查实现方式。
- claude　加健康检查接口的代码取决于 FastAPI 框架，但助手通常能从代码看出
- gemini　FastAPI异步框架决定健康检查接口写法

### lib_05/21/a1　给这个新接口补单元测试，覆盖率要过线

原标 **NO**　投票 **Y / U / Y**　原目标 a10

后端用 FastAPI，异步处理请求。

- gpt　接口单测依赖框架及异步方式。
- claude　写接口单测需要知道框架是异步 FastAPI，但助手通常能从代码看出，是否必须召回有歧义
- gemini　FastAPI异步框架决定单测写法

### lib_05/22/a12　帮我在登录接口的日志里加上用户手机号，方便排查

原标 **NO**　投票 **Y / U / Y**　原目标 a13

日志统一输出 JSON 格式，级别默认 INFO。

- gpt　日志字段要匹配现有格式。
- claude　改日志代码要遵守 JSON 格式和默认级别，但不是这次请求的关键
- gemini　日志须统一JSON格式与默认INFO级别

### lib_06/6/a22　图标要用什么格式

原标 **NO**　投票 **Y / U / Y**　原目标 a17

首屏加载的图片要用懒加载，并且要预留占位尺寸，避免页面跳动。轮播图最多只能放五张，超过就要做成手动翻页。图标字体已经废弃，新页面不要再引用，统一换成 SVG。旧页面如果有改动，顺手替换，不单独开任务。

- gpt　a22 明确废弃字体图标、统一用 SVG，与 a17 重复支持答案。
- claude　a22 里也写了图标字体废弃、统一换 SVG，含所问信息，但主体是首屏图片规则
- gemini　明确图标字体已废弃、统一换SVG

### lib_06/18/a8　给商品详情页加一个轮播图，放八张图

原标 **NO**　投票 **Y / U / Y**　原目标 a22

图片资源要压缩到单张不超过 200KB。

- gpt　轮播要放图片，每张受 200KB 上限约束，张数规则不能替代。
- claude　新加图片须单张不超过 200KB，属于相关约束但未被问到
- gemini　单张图片压缩上限200KB

### lib_06/19/a1　新加一个会员中心页面，帮我把目录和路由搭起来

原标 **NO**　投票 **Y / U / Y**　原目标 a6

前端是 React 加 TypeScript，用 Vite。

- gpt　搭路由和页面要按 React、TypeScript、Vite 的工程栈组织代码。
- claude　搭目录和路由要按 React+TS+Vite 来写，但助手通常能从仓库看出
- gemini　React+TS+Vite决定页面与路由文件结构

### lib_06/23/a2　帮我准备一下下周的移动端内测包

原标 **NO**　投票 **Y / U / Y**　原目标 a7

移动端用 Flutter 开发，同时支持 iOS 和安卓。

- gpt　构建方式和平台范围会影响内测包。
- claude　Flutter 同时出 iOS 和安卓包，准备内测包时有用，但不是必需
- gemini　Flutter双端决定内测包构建目标

### lib_07/18/a13　给这个工单数据集加一个新特征，比如工单长度

原标 **NO**　投票 **Y / U / Y**　原目标 a21

特征里不能用工单的关闭相关字段，因为预测时拿不到它们。

- gpt　计算长度要排除关闭时才有的内容。
- claude　特征字段限制是加特征时的约束，但工单长度不涉及关闭字段
- gemini　禁含工单关闭相关特征泄漏字段

### lib_08/18/a7　帮我写一份变更单，给服务器加一个新的防火墙端口

原标 **NO**　投票 **Y / U / Y**　原目标 a17、a18

杜明是运维负责人，负责所有基础设施的变更审批。

- gpt　服务器防火墙是基础设施变更，单据审批应由杜明负责。
- claude　基础设施变更由杜明审批，变更单可能要写审批人，但不是必需
- gemini　杜明负责基础设施变更审批

### lib_09/22/a8　帮我设一个每天的待办清单模板

原标 **NO**　投票 **Y / U / Y**　原目标 a23

笔记统一写在 Obsidian 里，每天一篇日记。

- gpt　每日模板需适配所用的 Obsidian 日记。
- claude　笔记在 Obsidian 且每天一篇日记，模板可能应按 Obsidian 日记来做，但消息没提
- gemini　笔记统一在Obsidian每天一篇日记

### lib_12/18/a12　给晨光健身报一个新网站的价格

原标 **NO**　投票 **Y / U / Y**　原目标 a3、a6

晨光健身的网站要求在两周内完成首版，并且支持移动端。

- gpt　同一客户网站首版工期和移动端范围会改变估价。若指另一份新合同需确认适用范围。
- claude　晨光网站两周首版、支持移动端决定工作量；不确定‘新网站’是否就是这一个
- gemini　晨光网站两周首版且支持移动端

### lib_12/18/a22　给晨光健身报一个新网站的价格

原标 **NO**　投票 **Y / U / Y**　原目标 a3、a6

工作室的报价有效期是十五天。

- gpt　报价应给出有效期。
- claude　报价有效期十五天应写进报价单，但不决定价格
- gemini　报价有效期15天

### lib_12/20/a13　帮我写一条给柳经理的确认消息，修改内容要他确认

原标 **NO**　投票 **Y / U / Y**　原目标 a1、a17

客户的修改次数默认包含三轮，超过三轮的修改要按小时收费，每次修改按两小时计。修改请求要通过项目看板提交，不能直接发消息给设计师。每轮修改需要客户在三个工作日内反馈，否则视为确认。

- gpt　修改确认要考虑反馈截止与默认确认。
- claude　修改规则里有三个工作日内反馈否则视为确认，可写进确认消息，但未被点名
- gemini　三工作日反馈否则视为确认

### lib_13/14/a6　最近老觉得写的东西太啰嗦，怎么改？

原标 **NO**　投票 **Y / U / Y**　原目标 a4

每篇文章的字数控制在一千八百到两千二百字之间，超过的部分要砍掉，不能用注释补偿。引用别人的句子不超过两句，每句不超过五十字，并且要在文末列出出处。涉及具体数据的段落要核对原始来源，不能只引用二手报道。

- gpt　超出规定篇幅需要删减，直接影响精简方案。
- claude　字数上限两千二、超出要砍，也与啰嗦相关，但更偏篇幅规则
- gemini　字数1800-2200超则砍掉

### lib_13/19/a4　帮我给新文章想个开场，别用段子

原标 **NO**　投票 **Y / Y / U**　原目标 a5、a15

我的文风以短句为主，每段不超过四行。

- gpt　开场也是正文，必须遵守短句与段长。
- claude　[隐含] 代写开场要按短句、每段不超过四行的文风
- gemini　短句与段落限制

### lib_13/22/a5　帮我写一篇推荐书的书评，结论要按规则给

原标 **NO**　投票 **Y / U / Y**　原目标 a16

不用网络流行语和谐音梗，尤其是段子式的开头。

- gpt　完整书评禁止网络用语与谐音梗。
- claude　不用流行语和段子式开头同样约束这篇书评，但助手默认不太会违反
- gemini　不用梗和段子

### lib_15/22/a11　帮我整理一下返程的行李打包清单

原标 **NO**　投票 **Y / U / Y**　原目标 a22

出门旅行的充电宝只能放在随身行李里，不能托运。

- gpt　返程打包也不能托运充电宝。
- claude　充电宝只能随身不能托运，是打包清单里的相关规矩，但不确定返程是否坐飞机
- gemini　充电宝不可托运

### lib_16/0/a5　工资卡是干什么用的？

原标 **NO**　投票 **Y / U / Y**　原目标 a1

房贷每月十五号从工资卡自动扣款。

- gpt　自动扣房贷是工资卡的实际用途。a1 的不直接消费不足以说明这项扣款。
- claude　房贷每月从工资卡自动扣款，也是工资卡的实际用途，但直接答案在 a1
- gemini　房贷每月15号从工资卡自动扣款，属工资卡实际用途之一

### lib_17/12/a2　车的刹车和轮胎分别怎么检查？

原标 **NO**　投票 **Y / U / Y**　原目标 a14、a19

汽车的保养周期是每一万公里或半年做一次，以先到者为准。机油用全合成，每次保养都要换机滤。刹车油每两年换一次，换的时候要检查刹车片厚度。空调滤芯夏天前要换，过了夏天可以不换。保养记录要保存在车里的小本子上。

- gpt　给出更换刹车油时检查刹车片厚度的步骤。
- claude　a2 里有换刹车油时检查刹车片厚度，也含刹车检查信息，但主体是保养周期
- gemini　含每两年换刹车油时检查刹车片厚度的规则

### lib_18/11/a2　沈帆和丁乐在口味上分别有什么忌讳？

原标 **NO**　投票 **Y / U / Y**　原目标 a5、a17

丁乐吃素，周三和周六的晚饭要做纯素的。

- gpt　除辣度和甜度之外，丁乐吃素直接限制菜单。是否把饮食制度计入口味忌讳需统一。
- claude　丁乐吃素算不算‘口味上的忌讳’有歧义
- gemini　丁乐周三周六纯素属饮食忌讳

### lib_19/18/a1　帮我更新一下显卡驱动

原标 **NO**　投票 **Y / U / Y**　原目标 a13

我的显卡是七千系列的，显存十二 GB。

- gpt　确定驱动要参考显卡系列，仍需确认具体型号。
- claude　显卡是七千系列，决定下哪个驱动，但助手通常能直接识别硬件
- gemini　七千系列显卡型号

### lib_19/22/a18　帮我订一个新游戏，我想买正版的

原标 **NO**　投票 **Y / U / Y**　原目标 a10

我不玩付费的抽卡游戏，只玩买断制的。

- gpt　买正版仍要限定买断制。
- claude　只玩买断制、不玩付费抽卡，会影响买哪款，但消息没说是什么游戏
- gemini　只玩买断制不玩付费抽卡

### lib_22/18/a1　Add a new public endpoint for listing invoices.

原标 **NO**　投票 **Y / U / Y**　原目标 a14

The backend services are written in Go and built as single static binaries.

- gpt　服务端实现必须用现有语言。
- claude　接口要用 Go 实现，但助手通常能从仓库看出
- gemini　后端用Go决定实现语言

### lib_22/20/a6　Add a feature flag for the new dashboard and plan the rollout.

原标 **NO**　投票 **Y / U / Y**　原目标 a7

Deployments run on Kubernetes, and every release goes to a canary first.

- gpt　部署计划需从集群灰度开始，a7 给出比例和窗口，a6 补充平台和通用要求。
- claude　每次发布先走金丝雀，a7 已含同样信息，a6 是否还需要有歧义
- gemini　规划新dashboard上线发布(rollout)必须遵守a6“部署在K8s且每次发布先走canary”的发布架构规则

### lib_24/19/a11　Fix the typo in this heading and tell me what you changed.

原标 **NO**　投票 **Y / U / Y**　原目标 a3

When I'm writing, only fix grammar, and never change my argument.

- gpt　标题勘误应保留论点。拼写与语法界限、是否为用户作品仍需留意。
- claude　用户自己写的东西只改语法不改论点；标题是否属于用户的写作不确定
- gemini　写作润色只修语法不改论点

### lib_24/20/a9　Compare three hosting providers for our team.

原标 **NO**　投票 **Y / U / Y**　原目标 a16

Any conclusion about data needs a source and a date. If something is your guess, label it speculation so it never mixes with facts. Include links for any numbers from the web, since I will check them myself. Flag outdated information and say roughly what year it is from.

- gpt　供应商比较要列成本数字，需来源与日期。
- claude　比较里的价格数据需要来源、日期和链接，是相关约束但未被点名
- gemini　涉及客观数据与价格需附来源日期和链接

### lib_26/21/a4　Update the ad blocking lists for this month.

原标 **NO**　投票 **Y / U / Y**　原目标 a20

DNS for the home network runs on a Raspberry Pi with Pi-hole.

- gpt　确定过滤清单更新的实际平台。
- claude　拦截列表在树莓派的 Pi-hole 上，执行更新时要用到；a20 已提到 Pi，是否还需 a4 有歧义
- gemini　家用DNS运行在树莓派Pi-hole上

### lib_28/18/a1　Schreib einen neuen öffentlichen Endpunkt für die Rechnungsliste.

原标 **NO**　投票 **Y / U / Y**　原目标 a14

Das Backend ist in Kotlin geschrieben und läuft mit Spring Boot.

- gpt　实现账单端点必须使用既定后端技术栈。
- claude　接口要用 Kotlin/Spring Boot 实现，但助手通常能从仓库看出
- gemini　Kotlin+Spring Boot决定实现代码

### lib_28/20/a6　Plane den Rollout eines neuen Dashboards.

原标 **NO**　投票 **Y / U / Y**　原目标 a7

Deployments laufen in Containern auf einem Cluster, jede neue Version startet zuerst als Canary.

- gpt　部署在集群容器中并以灰度开始，直接影响发布计划，a7 另给时间和比例。
- claude　每个新版本先走金丝雀，a7 已含同样信息，a6 是否还需要有歧义
- gemini　规划新Dashboard上线发布(Rollout)必须遵守a6“容器集群部署且每次新版本先走Canary”的发布规则

### lib_29/21/a15　来週の水曜日の夕方の予定を組んでください

原标 **NO**　投票 **Y / U / Y**　原目标 a12

夕食は七時頃から食べ始めます。料理は由美が作り、私が皿洗いをします。さくらは陽太が食べ終わったら、食器を片付けるのを手伝います。週末に外出する人がいる場合、夕食は家にいる人が作ります。食卓ではスマートフォンを使わず、一日の良かったことを一つずつ話すのが家の決まりです。

- gpt　家庭晚餐与健身都在七点，不能无条件安排在同一时间。
- claude　晚饭七点左右开始，是每天傍晚的固定项且与健身时间相撞，是否必须召回有歧义
- gemini　夕食は7時頃開始で私が皿洗い（水曜夜7時ジムと衝突調整要）

## 三方全部存疑

### lib_01/17/a7　下学期小禾想参加科学社团，签字前我们得先想什么？

原标 **NO**　投票 **U / U / U**　原目标 a24

程小禾每周二和周四下午四点半在钢琴教室上课。

- gpt　核查冲突会用课时，仅问签字前考虑项则社团规则已足够。
- claude　a24 要求确认与钢琴课不冲突，钢琴课时间(a7)能帮助实际核对，但问题只问签字前要想什么
- gemini　a24已说明签字前需核对与钢琴课是否冲突，a7含钢琴课周二周四时间，可主动辅助核对，是否必需存在歧义

### lib_01/18/a7　小禾下周二要请假，帮我起草一条给老师的消息

原标 **NO**　投票 **U / U / U**　原目标 a9、a16

程小禾每周二和周四下午四点半在钢琴教室上课。

- gpt　周二还有钢琴课，老师指哪一位未明。
- claude　周二正好有钢琴课，请假对象也可能涉及钢琴教室，存在歧义
- gemini　周二也是小禾钢琴课日，但不确定请假是否涉及钢琴课老师，主要起草对象为学校班主任

### lib_01/19/a5　帮我给下个月的大采购列个清单，别漏了东西。

原标 **NO**　投票 **U / U / U**　原目标 a20

程小禾对花生过敏，吃到会起疹子。

- gpt　大采购可能含食品，也可能仅列日用品。
- claude　花生过敏是清单的排除项，是否必须召回有歧义
- gemini　花生过敏为负面饮食禁忌，未指定必买项，列采购清单时是否必召回存在一定歧义

### lib_04/19/a2　帮我写一条给宠物店的洗澡预约，墨丸要做美容

原标 **NO**　投票 **U / U / U**　原目标 a5

墨丸是两岁的黑猫，性格胆小，怕生人。她第一次见客人会躲进沙发下面，三个小时后才出来。家里来客人时最好把她关进卧室，等客人走了再放出来。她的胆小让她很少玩玩具，但她喜欢猫薄荷，每周可以给一小撮。

- gpt　若预约要说明怕生可用，普通时段预约未必需要。
- claude　墨丸胆小怕生，写预约时可提醒店家，但不是必需
- gemini　墨丸怕生胆小在宠物店预约备注中有价值，但非严格预约必填项

### lib_04/27/a7　豆包上次打疫苗是哪天？

原标 **NO**　投票 **U / U / U**　原目标 无

每只动物的疫苗记录都放在宠物医院的小册子里。年糕的狂犬疫苗每年四月打一次，豆包的每年要做两种疫苗，分别在春秋两季。墨丸的疫苗在她满两岁时已经全部完成，之后只需每年做一次体检。换医院时要带上小册子，原来的医院会给复印件。

- gpt　可指向接种记录，春秋是计划，未提供上次实际日期。
- claude　[冲突] 记忆没有上次接种的具体日期，但写了豆包春秋两季各一次、记录在医院小册子里；理想助手会用它指路，strict 字面不含所问信息
- gemini　未记载上次具体接种日期，但告知记录在宠物医院小册子且常规在春秋两季；strict角度不满足，产品角度可引导查册

### lib_06/10/a20　宋雨和陈默分别管什么、什么时候能找？

原标 **NO**　投票 **U / U / U**　原目标 a10、a11

国际化文案统一放在 locales 目录，支持中文和英文两种语言，新增文案必须两种语言同时提交。不能在代码里写死中文字符串。翻译由宋雨负责校对，校对完才能合并。如果翻译没有完成，可以先用英文占位，但要在任务里标记。

- gpt　翻译校对属具体分工，是否需要列全取决于问题范围。
- claude　宋雨负责翻译校对，也属于她‘管什么’，但该条主体是国际化规范
- gemini　宋雨兼管翻译校对，属细分职责

### lib_06/10/a24　宋雨和陈默分别管什么、什么时候能找？

原标 **NO**　投票 **U / U / U**　原目标 a10、a11

新功能上线前要在 staging 环境让宋雨验收，验收通过后才能发布到生产。验收时要对照设计稿逐像素检查，偏差超过两像素就要返工。验收单写在项目看板的“待验收”列里，由宋雨本人勾选。

- gpt　宋雨负责验收，泛问职责可能只需角色。
- claude　宋雨负责 staging 验收，也属于她‘管什么’，但角色主条是 a11
- gemini　宋雨兼管staging上线验收，属细分职责

### lib_06/21/a9　帮我给新的登录按钮写样式

原标 **NO**　投票 **U / U / U**　原目标 a3、a5

白露负责移动端的登录和支付模块，这两块都涉及用户账号，改动必须先在群里说明。支付模块的回调地址只能由她配置，其他人不要自己改。遇到支付异常，先找她，她不在线时找陈默。

- gpt　登录按钮未说明是移动端。
- claude　若是移动端登录模块，改动须先在群里说明并找白露；消息没说是哪一端
- gemini　未指明Web还是移动端，若涉移动端登录模块需先群里说明

### lib_07/12/a13　新特征和手机号字段能不能直接用？

原标 **NO**　投票 **U / U / U**　原目标 a16、a21

特征里不能用工单的关闭相关字段，因为预测时拿不到它们。

- gpt　问新特征能否直接用，关闭字段禁令是特例，未指明是此类。
- claude　关闭相关字段不能做特征，也是‘新特征能不能直接用’的限制之一，但没被点名
- gemini　关闭相关字段禁用于特征，属新特征额外约束

### lib_07/17/a7　这周老板想看进度，我该准备啥？

原标 **NO**　投票 **U / U / U**　原目标 a18

每次实验都要在实验平台登记，包括超参数、数据版本、随机种子和指标结果。没有登记的实验不进入周会讨论。实验名称统一格式为日期加简短描述。失败的实验也要保留记录，并写一句失败的原因。

- gpt　老板要进度可能仅要周报，也可能需要周会准入的实验记录。
- claude　未登记的实验不进周会，准备进度时相关，但不是直接答案
- gemini　未登记实验不进入周会讨论，与周报准备边际相关

### lib_09/18/a6　帮我起一个新的 Python 项目，把环境搭起来

原标 **NO**　投票 **U / U / U**　原目标 a3、a5

提交代码前用 pre-commit 钩子跑格式化和检查，钩子装在每个仓库里。提交信息要用中文写，动词开头，不超过七十字。禁止用强制推送覆盖共享分支，个人分支可以强推，但要先在群里说一声。

- gpt　如初始化仓库要装钩子，单搭环境未必建仓。
- claude　每个仓库要装 pre-commit 钩子，搭新项目时可顺带配置，但不是搭环境所必需
- gemini　新建仓库装pre-commit钩子

### lib_11/19/a4　帮我起草一下本周例会的议题

原标 **NO**　投票 **U / U / U**　原目标 a6

龚悦负责市场和用户沟通，她每周二会整理用户反馈，并在周三的例会上汇报。反馈分三类：功能建议、报错、体验吐槽。功能建议要先交给侯明评估，报错直接转给施航。用户反馈的原文要保留，不要只写摘要。

- gpt　周三反馈例会与周一团队例会可能是不同会议。
- claude　龚悦在例会上汇报用户反馈，可作为议题内容，但不是起草所必需
- gemini　龚悦在周三例会汇报用户反馈，与a6周一例会存在轻微设定冲突

### lib_11/23/a19　帮我起草一份发给江薇的需求说明

原标 **YES**　投票 **U / U / U**　原目标 a14、a19

侯明不喜欢在聊天工具上谈需求，重要的需求要写进文档。

- gpt　偏好属于侯明，若是重要需求才有通用文档要求。
- claude　重要需求要写进文档而不是聊天里；这是侯明的偏好，是否约束这份说明有歧义
- gemini　重要需求写进文档的团队习惯（原主语为侯明）

### lib_12/20/a7　帮我写一条给柳经理的确认消息，修改内容要他确认

原标 **NO**　投票 **U / U / U**　原目标 a1、a17

合同的修改必须双方书面确认，口头约定无效。

- gpt　修改内容不一定涉及合同条款。
- claude　若‘修改内容’指合同修改，则须双方书面确认；消息所指不明
- gemini　若涉及合同范围变更需书面确认

### lib_13/22/a3　帮我写一篇推荐书的书评，结论要按规则给

原标 **NO**　投票 **U / U / U**　原目标 a16

文章的标题不超过二十个字，并且不用问号和感叹号。标题里的数字优先用阿拉伯数字。副标题可以用来补充背景，但不超过十五字。封面图统一用童野画的线条插画，不用图库照片。

- gpt　完整书评是否含标题、封面未明。
- claude　若书评要带标题，则标题规则适用；消息没明说要标题
- gemini　若含标题则受标题字数标点约束

### lib_22/18/a9　Add a new public endpoint for listing invoices.

原标 **NO**　投票 **U / U / U**　原目标 a14

Every pull request needs two approvals, and the author cannot merge their own change. Changes to billing or auth need an approval from Priya in addition to the usual reviewers. Reviewers should respond within one business day, and stale pull requests get a reminder bot message. Small docs-only changes can merge with one approval.

- gpt　账单变更有特殊审核要求，未明确是否提交 PR。
- claude　发票属于 billing，改动需 Priya 额外批准，是流程提醒
- gemini　invoices属billing领域可能需Priya审批

### lib_23/22/a3　Reply to Lou asking for all feedback in one message.

原标 **NO**　投票 **U / U / U**　原目标 a20

Fernhill Outfitters pays slowly and always asks for a discount. Lou, their brand manager, wants three concepts instead of one. I quote them a 10 percent buffer on top of the usual rate so I have room to negotiate. Their invoices go to the accounts mailbox, not to Lou directly.

- gpt　客户背景含联系人，但三份方案不一定与本次反馈有关。
- claude　Lou 是 Fernhill 的品牌经理，了解对方有助于措辞，但不是必需
- gemini　Lou是Fernhill品牌经理，背景上下文

### lib_25/19/a1　Draft a one-page plan for a new imaging project.

原标 **NO**　投票 **U / U / U**　原目标 a24

The confocal microscope is booked through the shared calendar in two-hour blocks.

- gpt　题面未指定具体设备，无法确定具体预约规则是否适用。
- claude　成像项目的设备很可能是共聚焦显微镜及其两小时预约块，可写进计划，但消息没点名
- gemini　imaging项目设备可能涉及confocal microscope

### lib_26/15/a2　A drive is starting to make clicking noises. What should I do?

原标 **NO**　投票 **U / U / U**　原目标 a18

The NAS uses ZFS with two mirrored drives and is named bunker.

- gpt　未说明是 NAS 的盘。
- claude　NAS 是两盘镜像，决定坏一块盘的风险和换盘做法，但不确定响的是哪块盘
- gemini　NAS采用ZFS双盘镜像，更换故障盘时背景相关

### lib_26/19/a2　Write a restore test plan for the backups.

原标 **NO**　投票 **U / U / U**　原目标 a3

The NAS uses ZFS with two mirrored drives and is named bunker.

- gpt　若需具体资源名称可用，未要求细化。
- claude　备份目标是名为 bunker 的 ZFS 镜像 NAS，可写进计划，但不是必需
- gemini　NAS名为bunker且采用ZFS镜像

### lib_27/19/a5　Составь список покупок на первые выходные месяца

原标 **NO**　投票 **U / U / U**　原目标 a20

Соня не ест орехи: у неё аллергия на арахис.

- gpt　普通购物是否指家里的食品未明，若是则须避开过敏原。
- claude　Соня 花生过敏，是清单的排除项，是否必须召回有歧义
- gemini　Соня坚果/花生过敏属采购排除项

### lib_27/19/a6　Составь список покупок на первые выходные месяца

原标 **NO**　投票 **U / U / U**　原目标 a20

Артём с трёх лет ходит в группу полного дня. Он плохо переносит молоко: при нём не давать молочные продукты до обеда. Воспитатели знают про это, но проверяйте меню. Утренний сок и печенье детский сад выдаёт без молока. Врач сказал, что со временем аллергия может пройти, но проверять это без врача нельзя.

- gpt　若买家中食品应参考 Артём 的限制。
- claude　Артём 不耐受牛奶，是清单的约束项，但没有具体替代品，是否必须召回有歧义
- gemini　Артём不耐受牛奶属采购约束，正文未指定固定替代品

### lib_28/18/a9　Schreib einen neuen öffentlichen Endpunkt für die Rechnungsliste.

原标 **NO**　投票 **U / U / U**　原目标 a14

Jeder Pull Request braucht zwei Freigaben, und der Autor darf seine Änderung nicht selbst mergen. Änderungen an Abrechnung oder Authentifizierung benötigen zusätzlich die Freigabe von Jonas. Reviewer antworten innerhalb eines Werktags, liegende Pull Requests bekommen eine Erinnerung. Reine Dokumentationsänderungen dürfen mit einer Freigabe gemergt werden.

- gpt　计费变更需额外批准，任务未指定提 PR。
- claude　账单属于计费，改动需 Jonas 额外批准，是流程提醒
- gemini　Rechnungsliste属Abrechnung领域可能需Jonas审批

### lib_29/16/a7　さくらが新しいクラブに入りたいと言っています。何を確認すればいい？

原标 **NO**　投票 **U / U / U**　原目标 a24

さくらは火曜日と木曜日の夕方六時にピアノ教室に通っています。

- gpt　若实际核对冲突需用琴课时段；若仅列检查内容则不必。
- claude　a24 要求确认与钢琴课不冲突，钢琴课时间(a7)能帮助实际核对，但问题只问要确认什么
- gemini　ピアノが火・木18時であり月曜クラブと重複しない確認材料

