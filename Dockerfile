FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg \
    PYTHONPATH=/workspace/pipeline

RUN apt-get update && apt-get install -y --no-install-recommends \
    gdal-bin \
    libgdal-dev \
    libgeos-dev \
    libproj-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

COPY requirements.txt /workspace/
RUN pip install --no-cache-dir -r requirements.txt

COPY solver /workspace/solver
RUN pip install --no-cache-dir --no-deps ./solver

COPY LICENSE NOTICE COMMERCIAL_LICENSE.md PROVENANCE.md README.md DATA_ACCESS.md MANIFEST_SHA256.txt verify.py /workspace/
COPY pipeline /workspace/pipeline
COPY figures /workspace/figures
COPY data /workspace/data

CMD ["bash", "-lc", "sha256sum -c MANIFEST_SHA256.txt && python verify.py && pytest -q solver/tests/unit solver/tests/analytic/test_flux_lines.py solver/tests/analytic/test_normal_depth_boundary.py solver/tests/analytic/test_structures.py"]
