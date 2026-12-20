# A k3d node with GPU access: k3s on Ubuntu with the NVIDIA Container Toolkit,
# which rancher/k3s, a minimal image without a package manager, lacks. k3s finds
# nvidia-container-runtime and adds it to its containerd as the runtime of its
# RuntimeClass nvidia. The node needs no CUDA: the toolkit gives each pod the
# host's driver, and each pod brings its own CUDA. After k3d's CUDA guide
# (https://github.com/k3d-io/k3d/blob/main/docs/usage/advanced/cuda.md).

# The k3s version of the k3d cluster without a GPU.
FROM rancher/k3s:v1.35.5-k3s1@sha256:2074403abe1bded11ef3dde09d457e13be8e0b64c218b1c4f8269b4565cfbc65 AS k3s

FROM ubuntu:24.04@sha256:b70dd3c4c01054b2d52f59986b17a9b070612a0a8eee1bc8a8dde885bd120e18

# The toolkit and the libraries it depends on share one version.
ARG NVIDIA_TOOLKIT=1.20.3-1
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl gpg \
    && curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
       | gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg \
    && echo "deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://nvidia.github.io/libnvidia-container/stable/deb/\$(ARCH) /" \
       > /etc/apt/sources.list.d/nvidia-container-toolkit.list \
    && apt-get update \
    && apt-get install -y --no-install-recommends \
       nvidia-container-toolkit=${NVIDIA_TOOLKIT} \
       nvidia-container-toolkit-base=${NVIDIA_TOOLKIT} \
       libnvidia-container-tools=${NVIDIA_TOOLKIT} \
       libnvidia-container1=${NVIDIA_TOOLKIT} \
    && apt-get purge -y curl gpg \
    && apt-get autoremove -y \
    && rm -rf /var/lib/apt/lists/*

# k3s's binaries, and the CNI plugins under its data folder. The rest of its
# image is its own minimal base: certificates, time zones and users, which
# Ubuntu has.
COPY --from=k3s /bin /bin
COPY --from=k3s /var/lib/rancher /var/lib/rancher

# k3s applies every manifest in this folder when the server starts.
COPY nvidia-device-plugin.yaml /var/lib/rancher/k3s/server/manifests/

VOLUME /var/lib/kubelet
VOLUME /var/lib/rancher/k3s
VOLUME /var/lib/cni
VOLUME /var/log

ENV PATH="$PATH:/bin/aux"

ENTRYPOINT ["/bin/k3s"]
CMD ["agent"]
