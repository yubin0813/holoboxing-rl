#!/usr/bin/env bash
# 在这台 Ubuntu 22.04 上安装 Docker + NVIDIA Container Toolkit，并导入 HoloBoxing 镜像。
# 用法（在你自己的终端里，不在我的沙箱里）：
#   bash setup-docker.sh            # 只装 Docker + GPU 支持
#   bash setup-docker.sh --load     # 装完后顺便 docker load 镜像
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IMAGE_TAR="$HERE/holoboxing-eval-v12-amd64/holoboxing-eval-v12-amd64.tar.gz"
IMAGE_REF="horizonrobotics/holomotion:holoboxing-eval-v12-amd64"

say() { printf '\n\033[1;36m==> %s\033[0m\n' "$*"; }
die() { printf '\033[1;31m错误: %s\033[0m\n' "$*" >&2; exit 1; }

[ "$(id -u)" -eq 0 ] && SUDO="" || SUDO="sudo"

say "环境检查"
. /etc/os-release
[ "${ID:-}" = "ubuntu" ] || die "这个脚本按 Ubuntu 写的，当前是 ${ID:-unknown}"
echo "系统: $PRETTY_NAME / 内核 $(uname -r)"
if ! command -v nvidia-smi >/dev/null; then
  die "没找到 nvidia-smi。先装显卡驱动：sudo ubuntu-drivers install && 重启"
fi
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader || die "nvidia-smi 执行失败（驱动没跑起来？）"
df -h / | tail -1

say "1/5 安装 Docker Engine（Ubuntu 官方源，版本约 29.x）"
if command -v docker >/dev/null; then
  echo "已安装: $(docker --version)  —— 跳过"
else
  $SUDO apt-get update
  $SUDO DEBIAN_FRONTEND=noninteractive apt-get install -y docker.io
fi
$SUDO systemctl enable --now docker
$SUDO docker --version

say "2/5 把当前用户加入 docker 组（免 sudo 调用）"
if id -nG "$USER" | tr ' ' '\n' | grep -qx docker; then
  echo "已在 docker 组"
else
  $SUDO usermod -aG docker "$USER"
  echo "已加入。注意：需要重开终端或执行 newgrp docker 才生效"
fi

say "3/5 安装 NVIDIA Container Toolkit（让容器能用 GPU）"
if command -v nvidia-ctk >/dev/null; then
  echo "已安装: $(nvidia-ctk --version 2>/dev/null | head -1)  —— 跳过"
else
  $SUDO apt-get install -y curl gnupg
  curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
    | $SUDO gpg --dearmor --yes -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
  curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
    | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
    | $SUDO tee /etc/apt/sources.list.d/nvidia-container-toolkit.list >/dev/null
  $SUDO apt-get update
  $SUDO DEBIAN_FRONTEND=noninteractive apt-get install -y nvidia-container-toolkit
fi

say "4/5 把 nvidia runtime 配置到 Docker 并重启"
$SUDO nvidia-ctk runtime configure --runtime=docker
$SUDO systemctl restart docker
sleep 2
$SUDO docker info --format '{{json .Runtimes}}' | tr ',' '\n' | grep -i nvidia \
  || die "docker 里没看到 nvidia runtime，检查 /etc/docker/daemon.json"
echo "nvidia runtime 已就绪"

say "5/5 验证 GPU 直通"
if [ -f "$IMAGE_TAR" ]; then
  echo "（用你的镜像跑 nvidia-smi，这步也能顺便验证镜像能被 GPU 使用）"
  $SUDO docker run --rm --gpus all --entrypoint nvidia-smi "$IMAGE_REF" -L 2>/dev/null \
    || echo "镜像还没 load，跳过这项；先 load 再测"
else
  echo "没找到镜像归档，跳过"
fi

if [ "${1:-}" = "--load" ]; then
  [ -f "$IMAGE_TAR" ] || die "找不到 $IMAGE_TAR"
  say "导入镜像（约 9.6 GiB，需要几分钟）"
  time $SUDO docker load -i "$IMAGE_TAR"
  say "验证"
  $SUDO docker image inspect --format 'Id:   {{.Id}}
Arch: {{.Architecture}}/{{.Os}}
Tag:  {{index .RepoTags 0}}' "$IMAGE_REF"
  $SUDO docker run --rm --gpus all --entrypoint nvidia-smi "$IMAGE_REF" -L
  say "完成。提示：确认无误后可以删掉 3.7 GB 的 tar.gz 归档腾空间"
fi

say "全部就绪"
cat <<EOF
后续用法（新开终端，或先执行 newgrp docker）：

  export HOLOBOXING_IMAGE="$IMAGE_REF"
  cd "$HERE/HoloMotion"
  ./holoboxing/run.sh --validate models/my_policy.onnx

如果 run.sh 报 image not found，加 --image "$IMAGE_REF"。
EOF