"""Phase 1: listen to the microphone and print every sharp sound."""
import argparse
import queue
import sys

import numpy as np
import sounddevice as sd

from .audio import Microphone
from .onset import MIN_PEAK, OnsetDetector


def main():
    parser = argparse.ArgumentParser(prog="acoustic_macro")
    parser.add_argument("--device", type=int, help="microphone number")
    parser.add_argument("--list-devices", action="store_true")
    parser.add_argument("--debug", action="store_true", help="show live levels")
    parser.add_argument("--min-peak", type=float, default=MIN_PEAK)
    args = parser.parse_args()

    if args.list_devices:
        print(sd.query_devices())
        return

    detector = OnsetDetector(min_peak=args.min_peak)
    count = blocks = lost = 0
    loudest = 0.0

    try:
        with Microphone(args.device) as mic:
            print("Listening. Snap or clap! Press Ctrl+C to stop.")
            while True:
                block = mic.read()

                for clip in detector.process(block):
                    count += 1
                    peak = np.max(np.abs(clip))
                    print(f"PEAK #{count}  level={peak:.2f}")

                # In debug mode, print the levels every 0.5 seconds.
                blocks += 1
                loudest = max(loudest, float(np.max(np.abs(block))))
                if args.debug and blocks % 50 == 0:
                    print(f"  loudest={loudest:.3f}  "
                          f"needed={detector.threshold:.3f}")
                    loudest = 0.0

                if mic.lost > lost:
                    lost = mic.lost
                    print(f"Warning: lost audio blocks ({lost})", file=sys.stderr)
    except KeyboardInterrupt:
        print(f"\nStopped. Peaks found: {count}")
    except queue.Empty:
        sys.exit("No sound from the microphone. Try another --device.")
    except (sd.PortAudioError, ValueError) as error:
        sys.exit(f"Microphone error: {error}\nTry --list-devices.")


if __name__ == "__main__":
    main()
