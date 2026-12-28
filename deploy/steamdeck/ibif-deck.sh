#!/usr/bin/env bash
# IBIF napari on a Steam Deck (SteamOS, Desktop Mode): install, update, start, uninstall.
#
#   bash ibif-deck.sh              install, or update an existing installation
#   bash ibif-deck.sh uninstall    remove the app (keeps models, settings and your data)
#
# Everything goes in the home folder, because SteamOS replaces its read-only system partition
# at every update: no sudo, no pacman, no developer mode. See docs/steam-deck.md.
#
# Environment variables, for testing:
#   IBIF_REF          branch, tag or commit to install (default: the one installed last,
#                     else dev/cellpose3)
#   IBIF_TORCH_INDEX  package index for PyTorch (default: PyTorch's CPU builds)
set -euo pipefail

REPO="CU-IBIF/Napari_Cellpose"
DEFAULT_REF="dev/cellpose3"
TORCH_INDEX="${IBIF_TORCH_INDEX:-https://download.pytorch.org/whl/cpu}"
# InstanSeg's models cannot be read by PyTorch 2.16 or later, so stay below it.
TORCH="torch<2.16"
MAMBA_URL="https://github.com/mamba-org/micromamba-releases/releases/latest/download/micromamba-linux-64"
NEED_GB=8

DATA="${XDG_DATA_HOME:-$HOME/.local/share}"
APP="$DATA/ibif-napari-deck"   # everything this script installs, apart from the menu entry
ENV="$APP/env"
SELF="$APP/ibif-deck.sh"
LOG="$APP/ibif-napari.log"
MENU="$DATA/applications/ibif-napari.desktop"
MIME="$DATA/mime/packages/ibif-napari.xml"

say() { printf '\n\033[1m%s\033[0m\n' "$*"; }
die() { printf '\nError: %s\n' "$*" >&2; exit 1; }

clean_environment() {
    # Settings of Steam, the desktop or another Python must not leak into this one.
    unset PYTHONPATH PYTHONHOME LD_LIBRARY_PATH QT_PLUGIN_PATH QT_QPA_PLATFORM_PLUGIN_PATH
    export PYTHONNOUSERSITE=1
}

check_computer() {
    [ "$(uname -s)-$(uname -m)" = "Linux-x86_64" ] || die "this installer is for Linux on x86-64 (a Steam Deck)."
    [ "$(id -u)" -ne 0 ] || die "run this without sudo: it installs in your own home folder."
    command -v curl >/dev/null || die "curl is not installed."
    if [ -x "$ENV/bin/python" ] && pgrep -u "$(id -u)" -f "^$ENV/bin/python" >/dev/null 2>&1; then
        die "IBIF napari is running: close it, then run this again."
    fi
    mkdir -p "$APP"
    if [ ! -f "$APP/installed" ]; then
        local free
        free=$(df -Pk "$APP" | awk 'NR==2 {print int($4 / 1048576)}')
        [ "$free" -ge "$NEED_GB" ] || die "$free GB free in your home folder; the installation needs $NEED_GB GB."
    fi
}

get_micromamba() {
    [ -x "$APP/bin/micromamba" ] && return
    say "Getting micromamba (it provides Python and git)…"
    mkdir -p "$APP/bin"
    curl -fL --retry 3 --progress-bar -o "$APP/bin/micromamba.part" "$MAMBA_URL"
    local want
    want=$(curl -fsSL --retry 3 "$MAMBA_URL.sha256" | awk '{print $1}')
    [ "$(sha256sum "$APP/bin/micromamba.part" | awk '{print $1}')" = "$want" ] \
        || die "the micromamba download is damaged; run this again."
    chmod +x "$APP/bin/micromamba.part"
    mv "$APP/bin/micromamba.part" "$APP/bin/micromamba"
}

make_environment() {
    [ -f "$APP/env-ready" ] && return
    say "Creating the Python environment…"
    rm -rf "$ENV"   # an earlier try that did not finish
    "$APP/bin/micromamba" create -y -q --no-rc -r "$APP/mamba" -p "$ENV" \
        --override-channels -c conda-forge "python=3.12" pip git
    rm -rf "$APP/mamba"   # the download cache
    touch "$APP/env-ready"
}

install_packages() {
    local ref="$1" pip=("$ENV/bin/python" -m pip --disable-pip-version-check)
    export PATH="$ENV/bin:$PATH"   # pip needs git
    say "Installing PyTorch (CPU build)…"
    # From its own index first: PyPI's PyTorch brings about 4 GB of NVIDIA libraries.
    "${pip[@]}" install "$TORCH" torchvision --index-url "$TORCH_INDEX"
    say "Installing IBIF napari ($ref); this takes several minutes…"
    "${pip[@]}" install --upgrade "$TORCH" "ibif-napari @ git+https://github.com/$REPO@$ref"
    # pip keeps the installed app when its version number has not changed; get the new code anyway.
    if [ -f "$APP/installed" ]; then
        "${pip[@]}" install --force-reinstall --no-deps "ibif-napari @ git+https://github.com/$REPO@$ref"
    fi
    # pip keeps an installed vtea-core when only its pinned commit has changed.
    local vtea
    vtea=$("$ENV/bin/python" - <<'PY'
import json
from importlib.metadata import distribution, requires
want = next(r for r in requires("ibif-napari") if r.startswith("vtea-core"))
have = json.loads(distribution("vtea-core").read_text("direct_url.json") or "{}")
if have.get("vcs_info", {}).get("commit_id", "?") not in want:
    print(want)
PY
    )
    if [ -n "$vtea" ]; then
        say "Updating vtea-core…"
        "${pip[@]}" install --force-reinstall --no-deps "$vtea"
    fi
    "${pip[@]}" cache purge >/dev/null 2>&1 || true
}

get_models() {
    say "Downloading Cellpose 3's models (about 100 MB)…"
    "$ENV/bin/ibif-napari" --download-models --model cyto3 2>"$APP/models.log" \
        || printf '\nThe models could not be downloaded now (details: %s).\nThe app fetches each one when it is first used.\n' "$APP/models.log"
}

make_menu_entry() {
    say "Adding IBIF napari to the application menu…"
    local icon
    icon=$("$ENV/bin/python" -c 'import importlib.util as u, pathlib as p; print(p.Path(u.find_spec("ibif_napari").origin).parent / "icons/segmentation.png")')
    cp "$icon" "$APP/icon.png"
    mkdir -p "$(dirname "$MENU")" "$(dirname "$MIME")"
    cat > "$MENU" <<DESKTOP
[Desktop Entry]
Type=Application
Name=IBIF napari
Comment=View, segment and measure microscope images
Exec="$SELF" start %F
Icon=$APP/icon.png
Terminal=false
Categories=Science;
MimeType=image/x-nikon-nd2;image/x-zeiss-czi;image/x-leica-lif;
Actions=x11;update;

[Desktop Action x11]
Name=Start in X11 mode (if images stay blank)
Exec="$SELF" start-x11

[Desktop Action update]
Name=Update IBIF napari
Exec=konsole --hold -e "$SELF" update
DESKTOP
    cat > "$MIME" <<'XML'
<?xml version="1.0" encoding="UTF-8"?>
<mime-info xmlns="http://www.freedesktop.org/standards/shared-mime-info">
  <mime-type type="image/x-nikon-nd2"><comment>Nikon ND2 image</comment><glob pattern="*.nd2"/></mime-type>
  <mime-type type="image/x-zeiss-czi"><comment>Zeiss CZI image</comment><glob pattern="*.czi"/></mime-type>
  <mime-type type="image/x-leica-lif"><comment>Leica LIF image</comment><glob pattern="*.lif"/></mime-type>
</mime-info>
XML
    refresh_menu
}

refresh_menu() {
    if command -v update-mime-database >/dev/null; then update-mime-database "$DATA/mime" || true; fi
    if command -v update-desktop-database >/dev/null; then update-desktop-database "$DATA/applications" || true; fi
}

install_app() {
    clean_environment
    check_computer
    local ref="${IBIF_REF:-$(cat "$APP/installed" 2>/dev/null || echo "$DEFAULT_REF")}"
    if [ "$(realpath "$0")" != "$(realpath -m "$SELF")" ]; then
        cp "$0" "$SELF.part"
        chmod +x "$SELF.part"
        mv "$SELF.part" "$SELF"
    fi
    get_micromamba
    make_environment
    install_packages "$ref"
    get_models
    make_menu_entry
    echo "$ref" > "$APP/installed"
    say "Done: IBIF napari $("$ENV/bin/python" -c 'from importlib.metadata import version; print(version("ibif-napari"))') is in the application menu (search for IBIF)."
}

get_script() {
    curl -fsSL --retry 3 -o "$2" "https://raw.githubusercontent.com/$REPO/$1/deploy/steamdeck/ibif-deck.sh"
}

update_app() {
    # With the newest version of this script, which may install differently.
    [ -f "$APP/installed" ] || die "IBIF napari is not installed."
    local ref new
    ref="${IBIF_REF:-$(cat "$APP/installed")}"
    new=$(mktemp)
    if ! get_script "$ref" "$new"; then
        # The branch installed for a test is gone once it is merged.
        ref="$DEFAULT_REF"
        get_script "$ref" "$new" || die "could not get the update from GitHub; check the internet connection."
    fi
    IBIF_REF="$ref" exec bash "$new" install
}

start_app() {
    clean_environment
    [ -x "$ENV/bin/ibif-napari" ] || die "IBIF napari is not installed; run: bash ibif-deck.sh"
    export PATH="$ENV/bin:$PATH"
    # cyto3 instead of the app's default, cpsam_v2, which is about 30 times slower on a CPU.
    local status=0
    "$ENV/bin/ibif-napari" --model cyto3 "$@" >"$LOG" 2>&1 || status=$?
    if [ "$status" -ne 0 ]; then
        local message="IBIF napari stopped with an error (code $status). Details: $LOG"
        echo "$message" >&2
        if command -v kdialog >/dev/null; then
            kdialog --title "IBIF napari" --detailederror "$message" "$(tail -n 25 "$LOG")" || true
        fi
    fi
    return "$status"
}

uninstall_app() {
    [ -d "$APP" ] || die "IBIF napari is not installed."
    rm -f "$MENU" "$MIME"
    refresh_menu
    rm -rf "$APP"
    say "IBIF napari is removed."
    echo "Kept: your data, the models in ~/.cellpose and the saved servers and settings in ~/.ibif-napari."
}

main() {
    case "${1:-install}" in
        install) install_app ;;
        update) update_app ;;
        uninstall) uninstall_app ;;
        start) shift; start_app "$@" ;;
        start-x11) shift; export QT_QPA_PLATFORM=xcb; start_app "$@" ;;
        *) die "unknown command '$1' (install, update, start, start-x11 or uninstall)" ;;
    esac
}

main "$@"; exit
