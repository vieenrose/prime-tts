"""python3 -m unittest discover -s v3/g2p/tests   (rule layer; no model files needed)"""
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from bopomofo import from_marked, from_pinyin  # noqa: E402
from frontend import Frontend, chunks  # noqa: E402
from symbols import SYM2ID, SYMBOLS  # noqa: E402
from text_norm import en_int, en_ordinal, normalize, zh_int  # noqa: E402

FE = Frontend(neural=False)


def reading(text):
    return " ".join(r for r in FE.readings(text) if r)


def phones(text):
    return " ".join(FE(text)["phones"])


class Numbers(unittest.TestCase):
    def test_zh(self):
        for n, want in [(0, "零"), (2, "二"), (10, "十"), (15, "十五"), (20, "二十"), (101, "一百零一"),
                        (110, "一百一十"), (2000, "兩千"), (4500, "四千五百"), (12580, "一萬兩千五百八十"),
                        (100000, "十萬"), (1000001, "一百萬零一"), (20000, "兩萬"), (100000000, "一億")]:
            self.assertEqual(zh_int(n), want, n)

    def test_en(self):
        self.assertEqual(en_int(12580), "twelve thousand five hundred eighty")
        self.assertEqual(en_ordinal(15), "fifteenth")
        self.assertEqual(en_ordinal(22), "twenty second")
        self.assertEqual(en_ordinal(30), "thirtieth")


class Entities(unittest.TestCase):
    def check(self, text, *wanted):
        out = normalize(text)
        for w in wanted:
            self.assertIn(w, out, text)

    def test_mobile(self):
        self.check("我的手機號碼是0987-654-321。", "零九八七,六五四,三二一")
        self.check("Call 0912-345-678 now.", "zero nine one two, three four five, six seven eight")

    def test_landline_and_extension(self):
        self.check("客服專線是02-2345-6789，分機1023。", "零二,二三四五,六七八九", "分機一零二三")
        self.check("Dial extension 3057 today.", "extension three zero five seven")

    def test_roc_and_iso_dates(self):
        self.check("請在民國115年3月31日前繳清。", "民國一百一十五年三月三十一日")
        self.check("2027年1月8號見。", "二零二七年一月八號")
        self.check("會議日期是2027-01-08。", "二零二七年一月八日")
        self.check("The meeting is on 2027-01-08.", "January eighth twenty twenty seven")
        self.check("Confirmed for March 15, 2027.", "March fifteenth twenty twenty seven")

    def test_time(self):
        self.check("下午3:30開會。", "三點半")
        self.check("See you at 3:30 PM.", "three thirty p m")
        self.check("From 7:00 AM to noon.", "seven a m")

    def test_money(self):
        self.check("繳清新台幣4,500元。", "新台幣四千五百元")
        self.check("價格是NT$500。", "新台幣五百元")
        self.check("The total is NT$12,580.", "twelve thousand five hundred eighty New Taiwan dollars")
        self.check("It costs $1.50 today.", "one dollar and fifty cents")

    def test_decimal_percent_temperature(self):
        self.check("降雨機率只有10%。", "百分之十")
        self.check("Sales rose 12.5% this year.", "twelve point five percent")
        self.check("今天最高溫36.5°C。", "攝氏三十六點五度")
        self.check("It will reach 36°C today.", "thirty six degrees Celsius")
        self.check("圓周率約3.14。", "三點一四")

    def test_email(self):
        self.check("Send it to service.desk@example.com please.", "service dot desk at example dot com")

    def test_address(self):
        self.check("台北市中正區重慶南路一段122號5樓。", "一百二十二號五樓")

    def test_counts(self):
        self.check("我買了2個。", "兩個")
        self.check("一共32000元。", "三萬兩千元")

    def test_serial_and_acronyms(self):
        self.check("Order AB1234CD ships.", "A B one two three four C D")
        self.assertEqual(phones("VIP"), "V IY AY P IY")
        for word in ("API", "AI", "TSMC", "PDF"):
            self.assertEqual(FE.english(word), " ".join(FE.english(c) for c in word))

    def test_brands(self):
        self.assertEqual(FE.english("Widevine"), "W AY1 D V AY2 N")
        self.assertEqual(FE.english("Google"), "G UW1 G AH0 L")

    def test_normalize_is_idempotent(self):
        for s in ["請在民國115年3月31日前繳清新台幣4,500元。", "Call 0912-345-678 at 3:30 PM."]:
            self.assertEqual(normalize(normalize(s)), normalize(s))


class Taiwan(unittest.TestCase):
    def test_lexicon(self):
        for text, want in [("垃圾", "ㄌㄜ4 ㄙㄜ4"), ("企業", "ㄑㄧ4 ㄧㄝ4"), ("星期", "ㄒㄧㄥ1 ㄑㄧ2"),
                           ("微軟", "ㄨㄟ2 ㄖㄨㄢ3"), ("角色", "ㄐㄧㄠ3 ㄙㄜ4")]:
            self.assertEqual(reading(text), want, text)

    def test_conj_override(self):
        self.assertEqual(FE.readings("我和你")[1], "ㄏㄢ4")
        self.assertEqual(FE.readings("世界和平")[2], "ㄏㄜ2")

    def test_simplified_input(self):
        self.assertEqual(FE("软件测试")["text"], "軟件測試")            # characters only, vocabulary kept

    def test_syllabic_vowel(self):
        self.assertEqual(phones("是"), "ㄕ ㄭ")

    def test_user_lexicon(self):
        fe = Frontend(neural=False)
        fe.add_override("阿里山", "ㄚ ㄌㄧˇ ㄕㄢ")
        self.assertEqual(fe.readings("阿里山"), ["ㄚ1", "ㄌㄧ3", "ㄕㄢ1"])
        with self.assertRaises(ValueError):
            fe.add_override("阿里山", "ㄚ")


class Inline(unittest.TestCase):
    def test_bopomofo_replaces(self):
        self.assertEqual(phones("垃圾[ㄌㄚ ㄐㄧ]"), "ㄌ ㄚ ㄐ ㄧ")
        self.assertEqual(phones("我和[ㄏㄜˊ]你"), "ㄨ ㄛ ㄏ ㄜ ㄋ ㄧ")
        self.assertEqual(FE("和[ㄏㄜˊ]")["tone_ids"], [2, 2])

    def test_bopomofo_standalone(self):
        self.assertEqual(phones("[ㄋㄧˇ]好"), "ㄋ ㄧ ㄏ ㄠ")

    def test_arpabet(self):
        r = FE("tomato[T AH0 M AA1 T OW0]")
        self.assertEqual(r["phones"], "T AH M AA T OW".split())
        self.assertEqual(r["tone_ids"], [0, 0, 0, 1, 0, 0])

    def test_digits_inside_override_survive(self):
        self.assertEqual(normalize("x [EY1] 3"), "x [EY1] three")

    def test_bad_override_is_flagged_not_dropped(self):
        with self.assertLogs("prime-g2p-tw", "WARNING"):
            r = FE("好[zzz]")
        self.assertIn("Z", r["phones"])


class Sandhi(unittest.TestCase):
    def tones(self, text):
        return FE(text)["tone_ids"]

    def test_bu_before_fourth(self):
        self.assertEqual(self.tones("不是")[:2], [2, 2])          # ㄅㄨˊ
        self.assertEqual(self.tones("不好")[:2], [4, 4])

    def test_yi(self):
        self.assertEqual(self.tones("一定")[0], 2)
        self.assertEqual(self.tones("一起")[0], 4)
        self.assertEqual(self.tones("一個")[0], 2)

    def test_yi_keeps_first_tone(self):
        self.assertEqual(self.tones("第一次")[2], 1)
        self.assertEqual(self.tones("十一月")[2], 1)

    def test_readings_stay_citation(self):
        self.assertEqual(FE.readings("不是")[0], "ㄅㄨ4")

    def test_inline_override_wins(self):
        self.assertEqual(self.tones("一[ㄧ]定")[0], 1)


class Output(unittest.TestCase):
    def test_symbol_table(self):
        self.assertEqual(len(SYMBOLS), 88)
        self.assertEqual(SYM2ID["ㄭ"], 87)

    def test_aligned_and_languages(self):
        r = FE("等一下的 meeting 可以嗎？")
        self.assertEqual({len(r[k]) for k in ("phones", "phone_ids", "tone_ids", "lang_ids", "dialect_ids")},
                         {len(r["phones"])})
        self.assertEqual(set(r["lang_ids"]), {0, 1, 2})

    def test_unknown_is_flagged(self):
        with self.assertLogs("prime-g2p-tw", "WARNING"):
            r = FE("好こ")
        self.assertEqual(r["unknown"], ["こ"])
        self.assertEqual(r["phones"][-1], "UNK")

    def test_chunks(self):
        text = "各位同仁早安，今天的週會有幾個重點要跟大家說明。首先，新版的 App 預計下個月上線。"
        parts = chunks(text)
        self.assertEqual("".join(parts), text)
        self.assertGreater(len(parts), 1)


if __name__ == "__main__":
    unittest.main()
