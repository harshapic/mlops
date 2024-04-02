from src.utils.all_utils import read_yaml, create_directory, save_local_df
import argparse
import pandas as pd
import os
from sklearn.linear_model import ElasticNet
import joblib


def train(params_path):

    params = read_yaml(params_path)

    train_data_path = "./artifacts/split_data_dir/train.csv"
    train_data = pd.read_csv(train_data_path)

    train_y = train_data["quality"]
    train_x = train_data.drop("quality", axis=1)

    alpha = params["model_params"]["ElasticNet"]["alpha"]
    l1_ratio = params["model_params"]["ElasticNet"]["l1_ratio"]
    random_state = params["base_params"]["random_state"]

    lr = ElasticNet(alpha=alpha, l1_ratio=l1_ratio, random_state=random_state)
    lr.fit(train_x, train_y)

    model_path = r"./artifacts/model_dir/ElasticNet.model"

    joblib.dump(lr, model_path)

if __name__ == '__main__':
    args = argparse.ArgumentParser()

    args.add_argument("--params", "-p", default="params.yaml")

    parsed_args = args.parse_args()

    train(params_path=parsed_args.params)
