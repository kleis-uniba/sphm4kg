python3 src/train_evaluate.py --datasets dbpedia_50k --models RIPPER --missing-rate 0.5 --label-hiding 0.5 --run-name ripper_mr05_lab05 --n-jobs 2
python3 src/train_evaluate.py --datasets yago3_39k --models RIPPER --missing-rate 0.5 --label-hiding 0.5 --run-name ripper_mr05_lab05 --n-jobs 2
python3 src/train_evaluate.py --datasets yago4_20 --models RIPPER --missing-rate 0.5 --label-hiding 0.5 --run-name  ripper_mr05_lab05 --n-jobs 2
python3 src/train_evaluate.py --datasets era_95 --models RIPPER --missing-rate 0.5 --label-hiding 0.5 --run-name  ripper_mr05_lab05 --n-jobs 2
python3 src/train_evaluate.py --datasets dbpedia_50k --models LogReg_PU --missing-rate 0.5 --label-hiding 0.5 --run-name pu_mr05_lab05 --n-jobs 2
python3 src/train_evaluate.py --datasets yago3_39k --models LogReg_PU --missing-rate 0.5 --label-hiding 0.5 --run-name pu_mr05_lab05 --n-jobs 2
python3 src/train_evaluate.py --datasets yago4_20 --models LogReg_PU --missing-rate 0.5 --label-hiding 0.5 --run-name  pu_mr05_lab05 --n-jobs 2
python3 src/train_evaluate.py --datasets era_95 --models LogReg_PU --missing-rate 0.5 --label-hiding 0.5 --run-name  pu_mr05_lab05 --n-jobs 2
