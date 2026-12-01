python3 src/train_evaluate.py --datasets dbpedia_50k --models RIPPER --missing-rate 0.5 --run-name ripper_mr05 --n-jobs 6
python3 src/train_evaluate.py --datasets yago3_39k --models RIPPER --missing-rate 0.5 --run-name ripper_mr05 --n-jobs 6
python3 src/train_evaluate.py --datasets yago4_20 --models RIPPER --missing-rate 0.5 --run-name  ripper_mr05 --n-jobs 6
python3 src/train_evaluate.py --datasets era_95 --models RIPPER --missing-rate 0.5 --run-name  ripper_mr05 --n-jobs 6
python3 src/train_evaluate.py --datasets dbpedia_50k --models LogReg_PU --missing-rate 0.5 --run-name pu_mr05 --n-jobs 6
python3 src/train_evaluate.py --datasets yago3_39k --models LogReg_PU --missing-rate 0.5 --run-name pu_mr05 --n-jobs 6
python3 src/train_evaluate.py --datasets yago4_20 --models LogReg_PU --missing-rate 0.5 --run-name  pu_mr05 --n-jobs 6
python3 src/train_evaluate.py --datasets era_95 --models LogReg_PU --missing-rate 0.5 --run-name  pu_mr05 --n-jobs 6
