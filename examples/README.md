# مثال الاستدلال • NTI • Fraud Review

TransactionID يربط جدول المعاملات بخصائص السجل. يفصل التدريب الصفوف زمنيًا ويعيد predict_bundle درجات النموذج المحدد.

من الجذر شغّل `python -m pip install -r requirements.txt` في بيئة مستقلة، ثم `python -m examples.review` مع بيانات الجولة الخامسة المحلية. اختبار الوحدة عبر `python -m pytest -q`.

الحقول المفقودة تردّ بخطأ 422 في واجهة النموذج القديم. راجع GET /features قبل إرسال POST /predict.

[ملفات التنفيذ](../docs/architecture/examples.md) · [الاختبارات](../CHECK-REPORT.md)

<!-- end-check -->
