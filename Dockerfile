# Solver image. Every arm uses this image. Solvers do not pip-install
# and do not call install_cmdstan. This file was not docker-built in the
# environment that sealed suite v4: docker was not installed. The lock
# file and solver/verify.log are the recorded image identity.
FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        python3 python3-venv python3-dev python3-pip g++ make curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m venv /opt/solver
ENV PATH=/opt/solver/bin:$PATH
COPY solver/requirements.lock /tmp/requirements.lock
RUN pip install --upgrade pip && pip install -r /tmp/requirements.lock
RUN python -c "import cmdstanpy; cmdstanpy.install_cmdstan(version='2.39.0')"
ENV CMDSTAN=/root/.cmdstan/cmdstan-2.39.0
WORKDIR /work
CMD ["python", "-c", "import cmdstanpy,pymc,jax,blackjax,numpyro,arviz,numpy,scipy; print(cmdstanpy.cmdstan_version())"]
