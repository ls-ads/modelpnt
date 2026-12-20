# Supply an approved, digest-pinned Python 3.10+ Linux image with the
# matching libc and native libraries. No compiler, pip step or public port.
ARG PYTHON_BASE
FROM ${PYTHON_BASE}
WORKDIR /opt/modelpnt/bootstrap
COPY bootstrap.py ./
USER 65532:65532
ENTRYPOINT ["python3", "-I", "-B", "/opt/modelpnt/bootstrap/bootstrap.py"]
CMD ["--help"]
