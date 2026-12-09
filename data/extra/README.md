# Свои/синтетические данные для дообучения

Сюда кладутся CSV с теми же колонками, что и data/train.csv (обязательно: subject, language, task, correct_answer, student_answer, ref_diagnosis, ref_hints, ref_check).
train/build_dataset.py подхватывает все *.csv из этой папки автоматически. Откуда данные и чем сгенерированы — описать в README.
