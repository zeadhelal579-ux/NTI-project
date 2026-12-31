"""Phase 1. Run from any directory with the project Python environment."""
from html import escape
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/raw"
REPORTS = ROOT / "reports"
ID = "TransactionID"
TIME = "TransactionDT"
TARGET = "isFraud"
KEYS = [ID, TIME, "TransactionAmt", "ProductCD", "card1", "card2", "addr1", "D1", "P_emaildomain", "card6"]


def load_split(name):
    source = RAW / f"{name}_transaction.csv"
    columns = KEYS + ([TARGET] if name == "train" else [])
    tx = pd.read_csv(source, usecols=columns)
    ident = pd.read_csv(RAW / f"{name}_identity.csv")
    ident.columns = ident.columns.str.replace(r"^id-", "id_", regex=True)
    if tx[ID].isna().any() or ident[ID].isna().any() or not ident[ID].isin(tx[ID]).all():
        raise ValueError(f"Invalid transaction or identity keys in {name}")
    tx = tx.merge(ident[[ID]].assign(has_identity=True), on=ID, how="left", validate="one_to_one")
    tx["has_identity"] = tx["has_identity"].notna()
    if tx[TIME].isna().any():
        raise ValueError(f"Missing transaction time in {name}")
    return tx.sort_values([TIME, ID]).reset_index(drop=True), ident


def missing_profile(name, identity, cutoff=None):
    counts = []
    rows = 0
    identity = identity.set_index(ID)
    for chunk in pd.read_csv(RAW / f"{name}_transaction.csv", chunksize=20000, low_memory=False):
        if cutoff is not None:
            chunk = chunk.loc[chunk[TIME] < cutoff]
        if chunk.empty:
            continue
        aligned = identity.reindex(chunk[ID])
        counts.append(pd.concat([chunk.isna().sum(), aligned.isna().sum()]))
        rows += len(chunk)
    return pd.concat(counts, axis=1).sum(axis=1).drop([ID, TARGET], errors="ignore") * 100 / rows


def risk_table(data, by):
    table = data.groupby(by, observed=True, dropna=False)[TARGET].agg(["size", "sum", "mean"])
    table["mean"] *= 100
    return table.rename(columns={"size": "العمليات", "sum": "حالات الاحتيال", "mean": "الاحتيال %"})


def history_table(data):
    rows = []
    for cols in [["card1"], ["card1", "addr1"], ["card1", "addr1", "D1"],
                 ["card1", "card2", "addr1", "P_emaildomain"]]:
        complete = data[cols].notna().all(axis=1)
        first_time = data.loc[complete].groupby(cols)[TIME].transform("min")
        seen = data.loc[complete, TIME].gt(first_time)
        rows.append([" + ".join(cols), complete.mean() * 100, 100 * seen.sum() / len(data)])
    return pd.DataFrame(rows, columns=["مفتاح تجميعي", "اكتمال المفتاح %", "لها تاريخ أسبق من إجمالي العمليات %"])


def main():
    train, train_id = load_split("train")
    test, test_id = load_split("test")
    if not train[TARGET].isin([0, 1]).all() or train[ID].isin(test[ID]).any():
        raise ValueError("Invalid labels or overlapping transaction IDs")
    submission = pd.read_csv(RAW / "sample_submission.csv", usecols=[ID])
    if not submission[ID].sort_values(ignore_index=True).equals(test[ID].sort_values(ignore_index=True)):
        raise ValueError("Submission keys differ from test transactions")

    cutoff = int(train[TIME].iloc[int(.8 * len(train))])
    dev = train.loc[train[TIME] < cutoff].copy()
    dev["أسبوع"] = 1 + (dev[TIME] - dev[TIME].min()) // (7 * 86400)
    weekly = risk_table(dev, "أسبوع")
    weekly["تغطية الهوية %"] = dev.groupby("أسبوع").has_identity.mean() * 100
    profile = pd.concat({"development_missing_pct": missing_profile("train", train_id, cutoff),
                         "test_missing_pct": missing_profile("test", test_id)}, axis=1)
    if profile.isna().any().any():
        raise ValueError("Unexpected difference in train and test fields after name normalization")
    profile["change_pp"] = profile.test_missing_pct - profile.development_missing_pct
    profile = profile.loc[profile.change_pp.abs().sort_values(ascending=False).index]

    dev["سجل الهوية"] = dev.has_identity.map({True: "موجود", False: "غائب"})
    identity_risk = risk_table(dev, "سجل الهوية")
    products = risk_table(dev, "ProductCD")
    product_id = risk_table(dev, ["ProductCD", "سجل الهوية"])
    amount = dev.groupby(TARGET).TransactionAmt.quantile([.5, .9, .99]).unstack()
    amount.columns = ["الوسيط", "المئين 90", "المئين 99"]
    high = dev.TransactionAmt.quantile(.99)
    tail = dev.TransactionAmt.ge(high)
    history = history_table(dev)
    gap = (test[TIME].min() - train[TIME].max()) / 86400
    split_info = pd.DataFrame(
        [[label, len(frame), frame[TIME].min(), frame[TIME].max(), frame.has_identity.mean()*100]
         for label, frame in [("التطوير", dev), ("التقييم النهائي", train.loc[train[TIME] >= cutoff]),
                              ("Kaggle test", test)]],
        columns=["الفترة", "العمليات", "أول ثانية", "آخر ثانية", "تغطية الهوية %"])
    REPORTS.mkdir(exist_ok=True)
    profile.index.name = "feature"
    profile.to_csv(REPORTS / "phase1_missingness.csv", float_format="%.4f")

    sections = []
    def section(title, note, table=None):
        sections.append(f"<h2>{escape(title)}</h2><p>{escape(note)}</p>")
        if table is not None:
            sections.append(table.to_html(index=False, border=0, float_format=lambda x: f"{x:,.2f}"))

    section("الداتا والتقسيمة الزمنية",
            f"راجَع التحليل {len(train):,} عملية معلّمة. آخر 20% محجوزة للتقييم النهائي في هذه الدورة. "
            f"حد الفصل هو TransactionDT = {cutoff:,}، وكل العمليات بنفس التوقيت تقع في نفس الفترة. "
            f"ملفات Kaggle test تبدأ بعد نهاية البيانات المعلّمة بحوالي {gap:.1f} يوم.", split_info)
    section("جودة الربط", f"يوجد {len(train_id):,} سجل هوية في التدريب و{len(test_id):,} في الاختبار. "
            "تحقق السكربت من تفرد مفاتيح المعاملات والهوية، وتبعية كل سجل هوية لمعاملة، وتطابق مفاتيح نموذج التسليم مع الاختبار. "
            "وُحّدت بادئة أعمدة الهوية في الذاكرة من id- إلى id_ عند المقارنة.")
    section("تغيّر الاحتيال خلال فترة التطوير",
            f"سُجّلت {dev[TARGET].sum():,} حالة احتيال من {len(dev):,} عملية ({100*dev[TARGET].mean():.2f}%). "
            "الأسابيع محسوبة من أول عملية، والأسبوع الأخير قد يكون جزئيًا.", weekly.reset_index())
    section("نوع المنتج وتوفر الهوية", "عدد الحالات بجانب النسبة يوضح حجم كل مجموعة.", products.reset_index())
    section("وجود سجل الهوية", "الجدول التالي يقارن نسبة الاحتيال داخل كل مجموعة.", identity_risk.reset_index())
    section("الهوية داخل كل منتج", "الاختلاف الكلي قد يعكس نوع المنتج. نقارن داخل المنتج عندما تتوفر المجموعتان.", product_id.reset_index())
    section("مبالغ المعاملات", f"المئين 99 للمبلغ في التطوير هو {high:,.2f}. العمليات عند هذا الحد أو فوقه تشمل "
            f"{100*dev.loc[tail,TARGET].sum()/dev[TARGET].sum():.2f}% من حالات الاحتيال. "
            "ده خط أساس بسيط لتجربة كشف الشذوذ. القيمة 1 في الجدول تعني احتيال.", amount.reset_index())
    section("القيم الناقصة", "أكبر عشرة تغيّرات في نسبة الغياب بين التطوير والاختبار. التغيّر بالنقاط المئوية، وإشارته الموجبة تعني زيادة الغياب في الاختبار. "
            "نسب أعمدة الهوية محسوبة على جميع العمليات بعد الربط.", profile.head(10).reset_index())
    sections.append('<p><a href="phase1_missingness.csv">تحميل نسب الغياب لكل الأعمدة</a></p>')
    section("تغطية المفاتيح المرشحة", "نحسب التاريخ عندما يكون المفتاح مكتملًا وظهر في ثانية أسبق. "
            "المقام هو كل معاملات التطوير. هذه المفاتيح تجمع معاملات متشابهة وقد يشترك فيها عدة عملاء.", history)
    section("الانتقال للمرحلة الثانية", "نجرّب مؤشرات غياب البيانات وخصائص تكرار العمليات والمبالغ السابقة لكل مفتاح. "
            "في المرحلة الثالثة نقيس كل مجموعة بإضافتها وحدها إلى LightGBM، ثم نختبر درجة Isolation Forest. "
            "في المرحلة الرابعة نقارن Average Precision وROC-AUC وعدد حالات الاحتيال المكتشفة عند نفس عدد التنبيهات.")
    page = """<!doctype html><html lang="ar" dir="rtl"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>تحليل بيانات الاحتيال</title>
<style>body{font:17px/1.65 system-ui;color:#152638;max-width:960px;margin:2rem auto;padding:0 1rem}
h2{color:#165e60;margin-top:2rem}table{border-collapse:collapse;display:block;overflow:auto;font-variant-numeric:tabular-nums}
td,th{padding:.3rem .8rem;border-bottom:1px solid #cfdbdf;text-align:start}thead{background:#eaf3f3}a{color:#005b80}</style>
<h1>المرحلة الأولى | تحليل بيانات الاحتيال</h1>"""
    (REPORTS / "phase1_eda.html").write_text(page + "\n".join(sections) + "</html>", encoding="utf-8")
    print(split_info.to_string(index=False))
    print(weekly.to_string(), products.to_string(), product_id.to_string(), history.to_string(index=False), sep="\n")
    print("Frauds:", dev[TARGET].sum(), "Top 1% amount fraud coverage:", dev.loc[tail,TARGET].sum()/dev[TARGET].sum())


if __name__ == "__main__":
    main()
