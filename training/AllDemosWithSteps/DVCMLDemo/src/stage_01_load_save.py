from src.utils.all_utils import read_yaml, create_directory
import argparse
import pandas as pd
import os

def get_data(config_path):
    config = read_yaml(config_path)

    remote_data_path = config["data_source_url"]
    df = pd.read_csv(remote_data_path, sep=";")

    
    raw_local_file_path=r"./artifacts/rawdata_local_dir/data.csv"
    
    df.to_csv(raw_local_file_path, sep=",", index=False)



if __name__ == '__main__':
    args = argparse.ArgumentParser()

    args.add_argument("--config", "-c", default="config/config.yaml")

    parsed_args = args.parse_args()

    get_data(config_path=parsed_args.config)
