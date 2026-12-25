# Сравнение DriveMoE и Driveπ0

Текущий отчёт находится в [main.pdf](main.pdf). Скрипты инференса и построения отчёта находятся в `01_OpenLoop/`.

Для повторения эксперимента скачайте [репозиторий авторов DriveMoE](https://github.com/Thinklab-SJTU/DriveMoE) в папку `DriveMoE` рядом с `01_OpenLoop`. Установите зависимости в соответствии с инструкцией авторов.

Скачайте данные [Bench2Drive](https://huggingface.co/datasets/rethinklab/Bench2Drive).

Скачайте веса `DriveMoE_base_bf16.pt` и `DrivePi0_Base_bf16.pt` из [хранилища авторов](https://huggingface.co/rethinklab/DriveMoE/tree/main) в `DriveMoE/ckpts/`. Туда же скачайте [PaliGemma 3B PT 224](https://huggingface.co/google/paligemma-3b-pt-224) в папку `paligemma-3b-pt-224/`.

Структура каталогов:

    MIPT_ITL_TASK/
    ├── 01_OpenLoop/
    │   ├── inference.py
    │   ├── report.py
    │   └── data/
    ├── DriveMoE/
    │   ├── config/
    │   ├── src/
    │   └── ckpts/
    │       ├── DriveMoE_base_bf16.pt
    │       ├── DrivePi0_Base_bf16.pt
    │       └── paligemma-3b-pt-224/
    └── main.pdf
