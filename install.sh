#!/usr/bin/env bash
set -euo pipefail

REPO_URL="https://github.com/habeascorpse2/PathEngine.git"
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

if [[ -f "$SCRIPT_DIR/Cargo.toml" ]]; then
    DEFAULT_DIR="$SCRIPT_DIR"
else
    DEFAULT_DIR="$HOME/PathEngine"
fi

PROJECT_DIR="$DEFAULT_DIR"
SKIP_APT=0
CREATE_DESKTOP=1

print_help() {
    cat <<'EOF'
PathGame Studio / PathEngine — Instalador para Ubuntu

Uso:
  ./install.sh [opções]

Opções:
  --dir <caminho>   Diretório de instalação/código-fonte
                    (padrão: diretório atual se houver Cargo.toml, senão ~/PathEngine)
  --skip-apt        Pula a instalação de pacotes do sistema via apt-get
  --no-desktop      Não cria atalho no menu de aplicativos (.desktop)
  -h, --help        Exibe esta ajuda e sai
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --dir)
            if [[ $# -lt 2 || -z "${2:-}" ]]; then
                echo "Erro: --dir exige um caminho válido." >&2
                exit 1
            fi
            PROJECT_DIR="$2"
            shift 2
            ;;
        --skip-apt)
            SKIP_APT=1
            shift
            ;;
        --no-desktop)
            CREATE_DESKTOP=0
            shift
            ;;
        -h|--help)
            print_help
            exit 0
            ;;
        *)
            echo "Opção desconhecida: $1" >&2
            print_help >&2
            exit 1
            ;;
    esac
done

echo "=== PathEngine / PathGame Studio — Instalador Ubuntu ==="
echo "Diretório alvo: $PROJECT_DIR"

if [[ "$SKIP_APT" -eq 0 ]]; then
    if ! command -v apt-get >/dev/null 2>&1; then
        echo "Erro: apt-get não encontrado. Este script é destinado ao Ubuntu/Debian." >&2
        exit 1
    fi

    SUDO=""
    if [[ "${EUID:-$(id -u)}" -ne 0 ]]; then
        if ! command -v sudo >/dev/null 2>&1; then
            echo "Erro: execute como root ou instale o 'sudo' para instalar dependências do sistema." >&2
            exit 1
        fi
        SUDO="sudo"
    fi

    echo "[1/5] Instalando dependências do sistema via apt-get..."
    $SUDO apt-get update
    $SUDO apt-get install -y --no-install-recommends \
        build-essential \
        pkg-config \
        curl \
        git \
        ca-certificates \
        libvulkan1 \
        vulkan-tools \
        mesa-vulkan-drivers \
        libx11-6 \
        libxcursor1 \
        libxrandr2 \
        libxi6 \
        libxkbcommon0 \
        libxkbcommon-x11-0 \
        libwayland-client0 \
        libpulse0 \
        xdg-desktop-portal \
        xdg-utils \
        fonts-noto-core \
        fonts-dejavu-core \
        fonts-liberation

    # Runtime GTK3 para diálogos nativos de arquivos (rfd), conforme versão do Ubuntu
    if apt-cache show libgtk-3-0t64 >/dev/null 2>&1; then
        $SUDO apt-get install -y --no-install-recommends libgtk-3-0t64 || true
    elif apt-cache show libgtk-3-0 >/dev/null 2>&1; then
        $SUDO apt-get install -y --no-install-recommends libgtk-3-0 || true
    fi
else
    echo "[1/5] Instalação via apt-get ignorada (--skip-apt)."
fi

echo "[2/5] Verificando código-fonte..."
if [[ -f "$PROJECT_DIR/Cargo.toml" ]]; then
    echo "Código-fonte encontrado em: $PROJECT_DIR"
else
    if ! command -v git >/dev/null 2>&1; then
        echo "Erro: git não encontrado para clonar $REPO_URL." >&2
        exit 1
    fi
    mkdir -p "$(dirname "$PROJECT_DIR")"
    echo "Clonando $REPO_URL em $PROJECT_DIR..."
    git clone "$REPO_URL" "$PROJECT_DIR"
fi

PROJECT_DIR="$(cd -- "$PROJECT_DIR" && pwd)"

echo "[3/5] Verificando toolchain Rust (rustup / cargo)..."
if [[ -f "$HOME/.cargo/env" ]]; then
    # shellcheck source=/dev/null
    source "$HOME/.cargo/env"
fi

if ! command -v cargo >/dev/null 2>&1; then
    echo "Instalando Rust estável via rustup..."
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
    if [[ -f "$HOME/.cargo/env" ]]; then
        # shellcheck source=/dev/null
        source "$HOME/.cargo/env"
    fi
fi

rustc --version
cargo --version

echo "[4/5] Compilando PathGame Studio em modo release..."
cd "$PROJECT_DIR"
cargo build --release --bin pathgame_engine

echo "[5/5] Criando lançador e atalho de sistema..."
BIN_DIR="$HOME/.local/bin"
LAUNCHER_PATH="$BIN_DIR/pathgame-studio"
mkdir -p "$BIN_DIR"

cat > "$LAUNCHER_PATH" <<EOF
#!/usr/bin/env bash
set -euo pipefail
cd "$PROJECT_DIR"
exec "./target/release/pathgame_engine" "\$@"
EOF
chmod +x "$LAUNCHER_PATH"

if [[ "$CREATE_DESKTOP" -eq 1 ]]; then
    APP_DIR="$HOME/.local/share/applications"
    DESKTOP_FILE="$APP_DIR/pathgame-studio.desktop"
    mkdir -p "$APP_DIR"
    cat > "$DESKTOP_FILE" <<EOF
[Desktop Entry]
Type=Application
Name=PathGame Studio
Comment=Engine 3D com Path Tracer Disney PBR e ReSTIR-PT
Exec=$LAUNCHER_PATH
Path=$PROJECT_DIR
Terminal=false
Categories=Development;Graphics;3DGraphics;
EOF
    if command -v update-desktop-database >/dev/null 2>&1; then
        update-desktop-database "$APP_DIR" >/dev/null 2>&1 || true
    fi
fi

echo
echo "Verificando suporte opcional ao NVIDIA OptiX AI Denoiser..."
if ldconfig -p 2>/dev/null | grep -q "libnvoptix.so.1" && ldconfig -p 2>/dev/null | grep -q "libcuda.so.1"; then
    echo "  ✓ libnvoptix.so.1 e libcuda.so.1 detectadas (NVIDIA OptiX AI Denoiser pronto para uso)."
else
    echo "  ℹ NVIDIA OptiX/CUDA não detectado neste sistema; o denoiser SVGF (À-Trous) será usado por padrão."
    echo "    (Para habilitar OptiX AI em GPUs NVIDIA RTX/GTX, instale o driver proprietário NVIDIA.)"
fi

echo
echo "=== Instalação concluída com sucesso! ==="
echo "Lançador instalado em: $LAUNCHER_PATH"
echo "O editor abre sempre em branco; o projeto de exemplo fica em:"
echo "  $PROJECT_DIR/examples/ColinaDoSino"
echo
echo "Como executar:"
echo "  pathgame-studio"
echo "Ou diretamente no diretório do projeto:"
echo "  cd \"$PROJECT_DIR\" && ./target/release/pathgame_engine"
echo
echo "Exemplo headless (captura PNG em Path Tracer + OptiX):"
echo "  pathgame-studio --screenshot captura.png --integrator pt-pure --denoiser optix --frames 8"

if [[ ":$PATH:" != *":$BIN_DIR:"* ]]; then
    echo
    echo "Aviso: '$BIN_DIR' não está no seu PATH atual."
    echo "Adicione ao ~/.bashrc: export PATH=\"\$HOME/.local/bin:\$PATH\""
fi
