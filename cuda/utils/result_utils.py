import json
import os
from math import inf
from utils.system_utils import replace_file


IMAGE_METRIC_KEYS = ("SSIM", "PSNR", "LPIPS")


def json_value(value):
    return "Infinity" if value == inf else value


def read_json(path):
    if not os.path.isfile(path):
        return {}
    with open(path) as stream:
        return json.load(stream, parse_constant=str)


def replace_json(path, data):
    replace_file(path, [json.dumps(data, indent=True, allow_nan=False).encode()])


def update_results_json(model_path, method, metrics, *, clear_keys=(), replace=False):
    path = os.path.join(model_path, "results.json")
    results = read_json(path)
    if not metrics and method not in results:
        return
    result = results[method] = {} if replace else results.get(method, {})
    for key in clear_keys:
        result.pop(key, None)
    result.update((key, json_value(value)) for key, value in metrics.items())
    replace_json(path, results)


def mean_image_metrics(scores):
    return {metric: values.mean().item() for metric, values in scores.items()}


def report_test_scores(model_path, method, names, scores):
    per_view_path = os.path.join(model_path, "per_view.json")
    per_view = read_json(per_view_path)
    if scores is not None:
        print("Method:", method)
        means = mean_image_metrics(scores)
        for metric, value in means.items():
            print(f"  {metric:<5}: {value:>12.7f}")
        print("")
        update_results_json(model_path, method, means, clear_keys=IMAGE_METRIC_KEYS)
        per_view[method] = {metric: dict(zip(names, map(json_value, values.tolist())))
                            for metric, values in scores.items()}
    else:
        update_results_json(model_path, method, {}, clear_keys=IMAGE_METRIC_KEYS)
        per_view.pop(method, None)
    replace_json(per_view_path, per_view)
