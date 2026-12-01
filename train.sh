python3 src/train_evaluate.py --datasets dbpedia_50k --models RIPPER --label-hiding 0.5 --run-name ripper_lab05 --n-jobs 6
python3 src/train_evaluate.py --datasets yago3_39k --models RIPPER --label-hiding 0.5 --run-name ripper_lab05 --n-jobs 6
python3 src/train_evaluate.py --datasets yago4_20 --models RIPPER --label-hiding 0.5 --run-name  ripper_lab05 --n-jobs 6
python3 src/train_evaluate.py --datasets era_95 --models RIPPER --label-hiding 0.5 --run-name  ripper_lab05 --n-jobs 6
python3 src/train_evaluate.py --datasets dbpedia_50k --models LogReg_PU --label-hiding 0.5 --run-name pu_lab05 --n-jobs 6
python3 src/train_evaluate.py --datasets yago3_39k --models LogReg_PU --label-hiding 0.5 --run-name pu_lab05 --n-jobs 6
python3 src/train_evaluate.py --datasets yago4_20 --models LogReg_PU --label-hiding 0.5 --run-name  pu_lab05 --n-jobs 6
python3 src/train_evaluate.py --datasets era_95 --models LogReg_PU --label-hiding 0.5 --run-name  pu_lab05 --n-jobs 6