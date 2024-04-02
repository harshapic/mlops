from src.utils.all_utils import read_yaml, create_directory, save_reports
import argparse
import pandas as pd
import os
import joblib
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import numpy as np


def evaluate_metrics(actual_values, predicted_values):
    rmse = np.sqrt(mean_squared_error(actual_values, predicted_values))
    mae = mean_absolute_error(actual_values, predicted_values)
    r2 = r2_score(actual_values, predicted_values)
    return rmse, mae, r2

def evaluate(params_path):

    params = read_yaml(params_path)
    
    test_data_path=r"./artifacts/split_data_dir/test.csv"
    
    test_data = pd.read_csv(test_data_path)

    test_y = test_data["quality"]
    test_x = test_data.drop("quality", axis=1)

    model_path = r"./artifacts/model_dir/ElasticNet.model"
    lr = joblib.load(model_path)

    predicted_values = lr.predict(test_x)
    rmse, mae, r2 = evaluate_metrics(test_y, predicted_values)

    scores_filepath = r"./artifacts/reports_dir/scores.json"
    scores = {
        "rmse": rmse,
        "mae": mae,
        "r2": r2,
    }
    save_reports(report=scores, report_path=scores_filepath)


if __name__ == '__main__':
    args = argparse.ArgumentParser()

    args.add_argument("--params", "-p", default="params.yaml")

    parsed_args = args.parse_args()

    evaluate(params_path=parsed_args.params)
