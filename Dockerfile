# Solver image documentation. Not built. Not the run path.
# Arms run as Cursor desktop windows. The run path is solver/install.sh
# and a fresh virtualenv from the hashed lock. NumPyro is not in the lock.
FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        python3 python3-venv python3-dev python3-pip g++ make curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m venv /opt/solver
ENV PATH=/opt/solver/bin:$PATH
COPY solver/requirements.hashed.txt /tmp/requirements.hashed.txt
RUN pip install --require-hashes --no-deps -r /tmp/requirements.hashed.txt
RUN python -c "import cmdstanpy; cmdstanpy.install_cmdstan(version='2.39.0')"
ENV CMDSTAN=/root/.cmdstan/cmdstan-2.39.0
WORKDIR /work
CMD ["python", "-c", "import cmdstanpy,pymc,jax,blackjax,arviz,numpy,scipy; print('numpy', numpy.__version__); print(cmdstanpy.cmdstan_version())"]
