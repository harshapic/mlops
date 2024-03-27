from src.utils.all_utils import read_yaml, create_directory, save_local_df
import argparse
import pandas as pd
import os
from sklearn.model_selection import train_test_split


def split_and_save(params_path):

    params = read_yaml(params_path)

    raw_local_file_path=r"./artifacts/rawdata_local_dir/data.csv"
    
    df = pd.read_csv(raw_local_file_path)

    split_ratio = params["base_params"]["test_size"]
    random_state = params["base_params"]["random_state"]

    train, test = train_test_split(df, test_size=split_ratio, random_state=random_state)
    
    train_data_path = r"./artifacts/split_data_dir/train.csv"
    test_data_path = r"./artifacts/split_data_dir/test.csv"

    for data, data_path in (train, train_data_path), (test, test_data_path):
        save_local_df(data, data_path)


if __name__ == '__main__':
    args = argparse.ArgumentParser()


    args.add_argument("--params", "-p", default="params.yaml")

    parsed_args = args.parse_args()


    split_and_save(params_path=parsed_args.params)
