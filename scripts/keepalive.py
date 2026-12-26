"""Bounded version of the background workload in run J. Requires CUDA PyTorch."""
import argparse
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=int, default=300)
    args = parser.parse_args()
    if args.seconds < 1:
        parser.error("Choose a positive duration")
    import torch
    x = torch.ones(8388608, device="cuda:0", dtype=torch.float32)
    print("32 MiB, 2 ms sleep on", torch.cuda.get_device_name(0), flush=True)
    end = time.monotonic() + args.seconds
    while time.monotonic() < end:
        x.add_(1)
        torch.cuda.synchronize()
        time.sleep(0.002)
    print("Keepalive finished")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Stopped")
