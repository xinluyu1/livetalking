import argparse
import os
import torch


def main(args):
  """
  Main function.
  """
  os.makedirs(args.output_dir, exist_ok=True)

  # 1) process track_params.pt file
  param_pt_path = os.path.join(args.data_dir, "track_params.pt")
  data = torch.load(param_pt_path)
  facial_mesh = data["vertices"]
  average_facial_mesh = torch.mean(facial_mesh, dim=0)
  data["mean_facial_mesh"] = average_facial_mesh
  data.pop("vertices")
  data.pop("exp")

  output_param_pt_path = os.path.join(args.output_dir, "track_params_basic.pt")
  torch.save(data, output_param_pt_path)
  print(data.keys())
  return 0


if __name__ == "__main__":
  parser = argparse.ArgumentParser()
  parser.add_argument('--data_dir', type=str, required=True)
  parser.add_argument("--output_dir", type=str, required=True)
  args = parser.parse_args()
  print(args, flush=True)
  main(args)
  
