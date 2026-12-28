# IBIF napari on a Steam Deck

IBIF napari runs in the Deck's **Desktop Mode**, installed in your home folder. It needs no `sudo`, no
developer mode and no changes to SteamOS, whose updates replace the system but not the home folder.

## Install

You need about 8 GB free and an internet connection.

1. Press **STEAM > Power > Switch to Desktop**.
2. Open this page in the Deck's browser, so you can copy the command instead of typing it.
3. Open **Konsole** (application menu, *System*) and paste (**Ctrl+Shift+V**, or right-click > *Paste*):

   ```bash
   curl -fsSLo ~/ibif-deck.sh https://raw.githubusercontent.com/CU-IBIF/Napari_Cellpose/dev/cellpose3/deploy/steamdeck/ibif-deck.sh && bash ~/ibif-deck.sh
   ```

4. When it says *Done*, open the application menu and search for **IBIF napari**. Right-click it to add it
   to the desktop or the task bar.

If the installation stops half-way, run the command again: it continues with what is missing. **STEAM + X**
opens the on-screen keyboard while Steam is running.

## Use

Start it from the menu, drag files onto its window, or right-click an ND2, CZI or LIF file >
*Open With* > *IBIF napari*. The first start takes longest.

- Segmentation runs on the Deck's processor (CPU). Cellpose starts with `cyto3`, a small Cellpose 3 model;
  `cpsam_v2`, the default on other computers, is about 30 times slower on a CPU. Draw a region first, or use a
  [GPU server](facility-server.md) for large stacks.
- The Deck's AMD GPU is not used. PyTorch does not support it officially, and builds that run on it have
  been reported to train networks wrongly.
- StarDist and InstanSeg are not included. PyTorch is kept below 2.16 so that InstanSeg can be added.

## Update

Right-click **IBIF napari** in the menu > *Update IBIF napari*, or run in Konsole:

```bash
~/.local/share/ibif-napari-deck/ibif-deck.sh update
```

## If something goes wrong

- **The image area stays blank or flickers:** right-click the menu entry > *Start in X11 mode*. Please
  report it, so that this can become the default.
- **It does not start:** the messages of the last start are in
  `~/.local/share/ibif-napari-deck/ibif-napari.log`.
- **The menu entry is missing:** switch to Gaming Mode and back, or run the installer again.

## Uninstall

```bash
~/.local/share/ibif-napari-deck/ibif-deck.sh uninstall
```

This keeps your data, the models (`~/.cellpose`) and your saved servers and settings (`~/.ibif-napari`).
