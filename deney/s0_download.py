"""s0: Ham veriyi UCI'den indirir ve SHA-256 özetlerini doğrular."""
import io
import urllib.request
import zipfile

from common import RAW, SHA256, UCI_URL, sha256, verify_raw


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    if not all((RAW / n).exists() for n in SHA256):
        data = urllib.request.urlopen(UCI_URL, timeout=60).read()
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            for name in list(SHA256) + ["allhypo.names"]:
                (RAW / name).write_bytes(z.read(name))
    verify_raw()
    for n in SHA256:
        print(f"{n}: {sha256(RAW / n)} OK")


if __name__ == "__main__":
    main()
