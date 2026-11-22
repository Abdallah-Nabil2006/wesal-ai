# بيانات الحروف — مصادر

## 1. بيانات خارجية عامة (pre-training)
- **المصدر**: Arabic Sign Language Letters Processed Dataset (Kaggle)
- **الرابط**: https://www.kaggle.com/datasets/mohamedebrahim88/arabic-sign-language-letters-dataset
- **الترخيص**: CC BY 4.0
- **طبيعة البيانات**: إحداثيات MediaPipe مستخرجة مسبقًا (21 نقطة × x,y,z = 63 ميزة)
- **ملاحظة**: هذه البيانات **ليست من جمع فريق المشروع**. استُخدمت كأساس للتدريب المسبق (pre-training).
- **التقسيم**: تم تقسيم الصفوف إلى ملفات بحجم 200 صف لتمثيل "أشخاص وهميين" بأسماء `external_public_NN.csv`، ليتوافق مع هيكل بيانات المشروع.
- **التطبيع (Normalization)**: تم تطبيع كل صف بنفس طريقة `HandExtractor.extract_normalized` (طرح الرسغ + القسمة على أكبر قيمة مطلقة) لضمان توافق التوزيع مع بيانات الفريق.
- **عدد العينات الكلي**: 6,398

## 2. بيانات فريق المشروع
- تُجمع باستخدام أداة `extract_to_csv` الخاصة بنا.
- تُحفظ بأسماء الأشخاص الحقيقيين.

## 3. إرشادات التقسيم (Train / Val Split)
> When splitting train/val, treat `external_public_*` as a separate source. Recommended: use it for pre-training, then fine-tune on team-collected data. Do not mix sources randomly in the same validation fold if evaluating cross-person generalization.

