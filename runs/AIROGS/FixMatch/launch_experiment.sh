#!/bin/bash

if [[ -z $1 ]]; then
    ACTION_NAME='list'
else
    ACTION_NAME=$1
fi

# 공통 및 기본 변수 설정
export num_workers=2
export total_hour=24
export num_classes=2
export use_pretrained='False'
export patience=20

export implementation='FixMatch'
export resume='None'  # ★ 명시적으로 문자열로 지정해야 함

export dataset_name='AIROGS'
export data_seed=0
export training_seed=0

export train_dir="/home/yspark/project/data"
mkdir -p $train_dir

export script="src.$implementation.$implementation"
export arch='wideresnet'
export train_epoch=5
export start_epoch=0

export l_train_dataset_path="/home/yspark/project/SplitData/labeled.csv"
export u_train_dataset_path="/home/yspark/project/SplitData/unlabeled.csv"
export val_dataset_path="/home/yspark/project/SplitData/validation.csv"
export test_dataset_path="/home/yspark/project/SplitData/test.csv"

# FixMatch 실험 관련 하이퍼파라미터 설정
export labeledtrain_batchsize=4
export mu=1
export unlabeledtrain_batchsize=4
export em=0
export temperature=1.0
export threshold=0.75

export optimizer_type='SGD'
export lr_schedule_type='CosineLR'
export lr_warmup_epochs=0
export lr_cycle_epochs=$train_epoch
export unlabeledloss_warmup_schedule_type='NoWarmup'
export unlabeledloss_warmup_pos=0.4

# 실행 방식 선택
if [[ $ACTION_NAME == 'submit' ]]; then
    sbatch ./do_experiment.slurm
elif [[ $ACTION_NAME == 'run_here' ]]; then
    bash ./do_experiment.slurm
fi
