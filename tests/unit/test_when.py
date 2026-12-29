from datetime import date

import pytest

from agents_memory_ledger.when import dated, typed

TUESDAY = date(2026, 12, 22)


@pytest.mark.parametrize("text, said", [
    ("明天去公司要带门禁卡吗", "明天（12月23日周三）去公司要带门禁卡吗"),
    ("明晚有空不,大后天呢", "明晚（12月23日周三）有空不,大后天（12月25日周五）呢"),
    ("周二和周四可以发版吗", "周二（12月22日周二）和周四（12月24日周四）可以发版吗"),
    ("这周一定的,下周一谁值班", "这周（12月21日到12月27日）一定的,下周一（12月28日周一）谁值班"),
    ("上周五那版,下下周五再发", "上周五（12月18日周五）那版,下下周五（2027年1月8日周五）再发"),
    ("下个月初还是月底", "下个月初（2027年1月初）还是月底（12月31日周四）"),
    ("周末和明年一月", "周末（12月26日到12月27日）和明年（2027年）一月"),
    ("后天天气怎么样", "后天（12月24日周四）天气怎么样"),
    ("Can I push tomorrow, or on Friday?", "Can I push tomorrow (Wednesday December 23), or on Friday (Friday December 25)?"),
    ("the day after tomorrow or next Monday", "the day after tomorrow (Thursday December 24) or next Monday (Monday December 28)"),
    ("Rent this month, due by the end of the month", "Rent this month (December 2026), due by the end of the month (Thursday December 31)"),
])
def test_a_day_is_worked_out_beside_its_words(text, said):
    assert dated(text, TUESDAY) == said and typed(said) == text


@pytest.mark.parametrize("text", [
    "每周三下午开会", "每个周五都要交周报", "周一到周五上班", "一周一次就行", "以前天天加班,以后天天早睡", "今后天气冷了", "然后天黑了",
    "every Monday we meet", "Mondays are slow", "Monday to Friday", "明天12月23日发版", "周四(12月24日)发版", "tomorrow, December 23, we ship", "3月底交",
])
def test_what_names_no_one_day_or_says_its_date_stays(text):
    assert dated(text, TUESDAY) == text == typed(text)


@pytest.mark.parametrize("text, words", [("这周三个会", "这周（"), ("这周日程很满", "这周（"), ("这周一直在忙", "这周（"), ("本周五天都在外地", "本周（")])
def test_a_count_after_the_week_is_no_weekday(text, words):
    assert dated(text, TUESDAY).startswith(words)


@pytest.mark.parametrize("text", ["Is it the old port (8080) or 9090?", "Is the big card (3080) free?"])
def test_a_number_somebody_put_in_brackets_is_no_date_that_was_added(text):
    assert typed(text) == text
