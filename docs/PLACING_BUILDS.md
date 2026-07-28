# Getting a generated build into Minecraft

`text2mc sample` writes `.schem` (Sponge v3), `.litematic` and vanilla `.nbt`.
Four ways to place one, in rough order of how little work they are.

## 1. WorldEdit / FAWE — easiest

Drop the `.schem` into the schematics folder:

| Platform | Path |
|---|---|
| Paper / Spigot | `<server>/plugins/WorldEdit/schematics/` |
| Fabric / Forge / NeoForge | `<instance>/config/worldedit/schematics/` |

Then in game:

```
//schem load mybuild
//paste          # at your feet
//paste -a -o    # skip air, use the schematic's own origin
```

WorldEdit 7.x reads and writes Sponge v3 by default, which is what we emit.
Works in singleplayer — WorldEdit ships a client-side Fabric/Forge build.

> **This is why the fixup pass exists.** `//paste` does **not** run block
> updates, and FAWE's fast-paste path explicitly skips neighbour notifications.
> A schematic whose fence connection flags are wrong will paste with every fence
> post disconnected and stay that way. `text2mc sample` runs
> `text2mc.blocks.fixup` before writing precisely so the pasted result is
> already correct. Pass `--raw` only if you want to see the model's unfixed
> output.

## 2. Vanilla structure block — no mods at all

Copy the `.nbt` to `<world>/generated/minecraft/structures/<name>.nbt`, then
either place a structure block in **Load** mode and type the name, or run:

```
/place template minecraft:<name> <x> <y> <z>
```

Note that vanilla's structure format stores a *sparse* block list, so a
structure written with air included will clear the volume it lands in, and one
written without air will overlay whatever is already there. `write_nbt_structure`
takes `include_air` for exactly that choice.

## 3. Litematica — for survival builders

Put the `.litematic` in `<instance>/schematics/`, load it from the Litematica
menu, and it renders as a ghost overlay you build against by hand. This is the
format most contemporary survival builders actually use.

## 4. Programmatic, for evaluation at scale

For scoring thousands of generated builds, do not start a game. Two options:

- **Offline**: `amulet-core` opens both world directories and `.schem` files.
  Keep it in a **separate virtualenv** — it pins `numpy<2` and will silently
  downgrade numpy in a torch environment.
- **Live**: the [GDMC-HTTP](https://github.com/Niels-NTG/gdmc_http_interface) mod
  plus `pip install gdpc` gives an HTTP block read/write API on `localhost:9000`,
  which is the fastest loop for iterating on a build in a running world.

## Version compatibility

Generated builds use the vanilla palette only, so they load on any version whose
block set contains the blocks used. The `DataVersion` we write defaults to
Minecraft 1.21.4 (`4189`); pass a different one to `write_schem` if you target
another version. Builds are **not** back-portable below 1.13 — that predates the
flattening, and numeric block ids would need a data-fixer.
