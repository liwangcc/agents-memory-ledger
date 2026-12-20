"""Review notes made after joining the votes. They never change the three frozen judgments."""
from collections import Counter
# Each entry refers to the entire message; the actual votes are always read separately.
NOTES={
'02/22':('范围','燃气和水电各有分法。若结算所有共同费用应补燃气，也要查主卧身份 a4。若只算水电则范围不同。'),
'03/0':('核文','同一条正文内的时间条件存在冲突。先核实或重写正文，避免直接改为正例。'),
'03/11':('核文','a5 涉及时点，也有条内矛盾。与本库另两题共用同一事实，合并处理。'),
'03/14':('核文','提醒受时间限制影响，身份也需要确认。此题与前两题共享 a5。'),
'03/19':('范围','a13 已含药物类别及备药流程。a3 另有细节，需确认请求是否要求这些字段。'),
'04/23':('范围','实际代订会用到联系方式。只做预约文案时，是否选这家医院仍需确认。'),
'05/10':('优先','a3 正文说明罗敏的职务，a16 正文只有时间。职业信息仅出现在 a16 的关键词里。'),
'06/10':('优先','陈默的联系方式和不能开会的时段直接回答“什么时候能找”。'),
'07/10':('优先','问角色时，外部合作对接人也是明确的正式身份。'),
'09/23':('优先','a17 只给字号，a2 才能确定终端程序和字体种类。'),
'11/23':('范围','a14 的主持人不能决定需求说明内容。a2 能确定接收人的设计职责，但不应擅自限定需求范围。a19 三方均存疑，整题一起裁决。'),
'12/19':('优先','a15 只说何时发。a11 的交付范围和确认人直接决定验收清单写什么。'),
'13/22':('优先','任务是写完整书评。文风、篇幅与引用、文章结构都影响正文。另核 a5 的禁用语和 a3 是否包含标题。'),
'14/16':('优先','进度表直接提供判断掌握程度的办法，与已标的月度自评可并用。'),
'18/21':('优先','为丁乐选生日餐厅，素食限制会排除不适用的选择。'),
'19/10':('优先','a6 直接约束账号共享，a11 只说对方电脑的画质。保留 a15，勿把登录限制外推成全面禁用电脑。'),
'19/12':('优先','存档的实际位置与自动备份周期补充管理办法。'),
'19/13':('优先','问抽卡规则，a6 另有申报和额度条件。与 a18 的游戏类型限制需分别解释。'),
'19/14':('优先','a17 给出判断显卡是否需要检查的阈值。单靠卡顿不能断定过热。'),
'19/18':('优先','a3 明确规定驱动更新后必须复查画质。'),
'19/20':('优先','备份还要考虑重要节点另存和删除前确认备份。'),
'19/21':('核文','周五约两小时与工作日一小时上限有冲突。两条都相关，需确认例外或约束优先级。'),
'21/17':('范围','核实签字范围是仅加入社团，还是包括学校课后活动许可和后续外出手续。'),
'21/20':('核文','食品采购要考虑成员饮食限制，但该事实中的过敏与替代品表述有潜在冲突。先核实合成文本。'),
'23/12':('优先','a9 给付款和交付时点，a7 仅列文件格式。'),
'24/22':('范围','答复顺序和长度会改变改写结果。先确定全局回答习惯是否已常驻，以及输入长是否足以触发 a5。'),
'24/23':('优先','全局配置修改同时受一般文件编辑的计划和确认要求约束。若已常驻，应从按需召回中去重。'),
'25/23':('范围','申请需要指名审批人时须把 PI 对应到具体姓名。只填角色时可不展开。'),
'27/16':('优先','明确要求不要影响舞蹈。比较日程需要已有的上课时间。'),
'29/21':('范围','周三晚上固定健身，若傍晚计划延续到七点就需考虑。与晚餐和接送安排一并检查。')}
def render(Q,D):
    def brief(z):return '、'.join(z) or '无'
    groups={};comb=Counter();qs=Counter()
    for d in D:groups.setdefault((d['library'],d['message_index']),[]).append(d)
    md=['# 三方一致改变判断的 30 道题','',
        '按题看原来的目标和三方共同提出的增减。数字都是库内零基消息号。分组和处理建议由 GPT 在对账后撰写，三方共同判断只指投票结果。','',
        '“优先”表示有明确答案或交付条件，建议先裁决。“核文”表示正文冲突或表述有风险。“范围”表示还需明确任务边界。没有应用任何标签修改。','']
    for priority in ['优先','核文','范围']:
        md.append('## '+{'优先':'优先裁决','核文':'先核实事实原文','范围':'先明确任务范围'}[priority])
        md.append('')
        for q in Q:
            if not q['unanimous_add'] and not q['unanimous_remove']:continue
            l,i=q['library'],q['message_index'];k=l[4:]+'/'+str(i)
            level,note=NOTES[k]
            if priority!=level:continue
            qs[level]+=1
            md.extend([f"### {l}/{i}　{q['query']}",'',
                f"旧目标 **{brief(q['original'])}**　建议补 **{brief(q['unanimous_add'])}**　建议去掉 **{brief(q['unanimous_remove'])}**",'',note,''])
            for d in groups[l,i]:
                if d['reverse_votes']==3:
                    comb[level]+=1
                    md.append(f"- **{d['fact_id']}**　{d['fact']}")
            if q['two_add']:md.append('- 另有两票建议补入　'+brief(q['two_add']))
            if q['all_uncertain']:md.append('- 另有三方存疑　'+brief(q['all_uncertain']))
            md.append('')
    assert sum(qs.values())==len(NOTES)==30 and sum(comb.values())==35
    md.insert(6,'　｜　'.join(f'{k} {qs[k]} 题，{comb[k]} 对' for k in ('优先','核文','范围'))+'\n')
    cases=['# 需要确定范围的判断','',
        '以下按题号列出恰好两票支持改变原标的 36 对，以及三票均存疑的 24 对。票序固定为 GPT、Claude、Gemini。Y 表示需要，N 表示不需要，U 表示存疑。各方对原标有异议时，下面保留对应的审计理由。','']
    for title,bucket in [('两票支持，一票明确反对','two_flip_one_original'),('两票支持，一票存疑','two_flip_one_uncertain'),('三方全部存疑','all_uncertain')]:
        cases.extend(['## '+title,''])
        for d in D:
            if d['bucket']!=bucket:continue
            v=' / '.join(d['votes'][w][0] for w in ('gpt','claude','gemini'))
            cases.extend([f"### {d['pair_id']}　{d['query']}",'',
             f"原标 **{d['original']}**　投票 **{v}**　原目标 {brief(d['original_targets'])}",'',d['fact'],''])
            cases.extend(f'- {w}　{reason}' for w,reason in d['reasons'].items())
            cases.append('')
    return {'unanimous.md':'\n'.join(md)+'\n','review.md':'\n'.join(cases)+'\n'}
