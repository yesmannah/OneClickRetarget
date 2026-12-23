# One Click Retarget

> **Download the program (Windows)** from the [Releases](https://github.com/yesmannah/OneClickRetarget/releases/latest) page, one of the two:
>
> - [OneClickRetarget-1.0.1-Setup.exe](https://github.com/yesmannah/OneClickRetarget/releases/latest/download/OneClickRetarget-1.0.1-Setup.exe): installs the program for your Windows account (no administrator rights needed), with a Start menu and a desktop shortcut; remove it again from "Installed apps".
> - [OneClickRetarget-1.0.1-win64.zip](https://github.com/yesmannah/OneClickRetarget/releases/latest/download/OneClickRetarget-1.0.1-win64.zip): no installation. Unpack the whole folder and start `OneClickRetarget.exe`.
>
> The green **Code > Download ZIP** button gives you the source code only: there is no `.exe` in it.

A desktop program that retargets skeletal animations from one character to another without any manual rig setup, and without a game engine. Pick a source character and a target character: the program finds the body parts of both, puts the target into the source's pose, plays the source's animations on the target live, exports them, and measures how closely the result follows the source.

It is a from-scratch port of the Unreal Engine plugin [One Click Retarget](https://github.com/yesmannah/OneClickRetarget-UE5.6). The plugin drives Unreal's IK Retargeter; this program does the math itself, so it needs neither Unreal nor any other engine.

![The One Click Retarget window: the source character on the left plays an animation and the target on the right follows it](docs/preview.png)

Every option of the plugin that makes sense outside Unreal is here under the same name. Bipeds only. glTF / GLB and BVH are read and written directly; FBX goes through Blender (see [File formats](#file-formats)).

## Running it

**Packaged program (Windows):** download `OneClickRetarget-<version>-Setup.exe` or `OneClickRetarget-<version>-win64.zip` from the [Releases](../../releases) page. The setup file installs the program for your Windows account with shortcuts and an uninstaller; the zip is unpacked into a folder of its own (Windows: right click, *Extract All*) and started with `OneClickRetarget.exe` at the top of that folder, next to the folders `_internal` and `fbx_converter`. Both carry everything the program needs, FBX support included (about 770 MB on disk). The files are not code-signed, so Windows SmartScreen asks once before running them: choose *More info*, then *Run anyway*. Requirements: Windows 10/11 64-bit, a graphics card with OpenGL 3.3 or later. (Both files are produced by the build step below; they are not stored in the repository.)

**From source (Windows, macOS, Linux):** Python 3.10 or newer.

```
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt        (macOS / Linux: .venv/bin/pip)
.venv\Scripts\python -m oneclickretarget
```

On Windows, `run.bat` does the last line for you.

To try it straight away, load `samples/alpha.glb` as the source and `samples/beta.glb` as the target.

## Usage

1. **Source Character** and **Target Character** (category *Characters*, top left): press **...** for each, or drop files on the window (the first becomes the source, the second the target). If they ended up the wrong way round, press **Swap Source / Target** in the top bar. The **✕** button next to a file removes that character from the window again (the file is not touched).
2. The preview shows both characters side by side, source on the left, target on the right. The source stands in its own **reference pose**, and the target is automatically put into **the same pose** (if the source is in an A-pose, a target modelled in a T-pose becomes an A-pose too).
3. The list on the left shows **only the animations of the source**. After loading, both characters stand in their reference pose and nothing plays. Click an animation and the source plays it while the target follows live. The search box above the list narrows it down (hidden animations are not retargeted). With **Animations From Folder** on (category Characters, on by default), the other files in the source's folder that have the same bones are listed at once as greyed rows and read in the background one after the other; the row of the file that is being read shows a small gauge at its right end and becomes a normal animation when the file is done; files with other bones, without animation or with a single pose are left out and named in the log. An FBX takes a few seconds per file the first time (Blender), later loads come from the cache. The source and the target are read on a worker thread as well: the window keeps drawing, the panel on the left is locked and a gauge under the status line runs until the character is there. No file format reports real progress, so every gauge shows the time passed against the time files of that size took before, and waits at 95 % until the file is really done. **Add Files...** loads more animations for the source from other files that use the same bone names (one BVH or FBX per animation, for example).
4. Select the animations to save (Ctrl or Shift for several, Ctrl+A for all) and press **Retarget N Animations...**
5. Choose the folder, the Prefix / Suffix and the format, and press **Export**. One file per animation is written, named Prefix + animation name + Suffix. Each file holds the target character with that one animation.
6. The log at the bottom shows the result and the measured error per chain.

About the preview:

- Left drag orbits, right drag pans, the wheel zooms, a double click resets the view.
- `Source Transform`, `Target Transform`: move, rotate or scale the two characters in the preview. This does not affect the saved animations. (Location is in source character heights, rotation in degrees.) Drag a number field left or right to change its value, as in Unreal (hold Ctrl for fine steps); a plain click lets you type.
- `Stay in Place` (off by default) keeps animations that walk away in view. It does not affect the saved animations.
- The **viewport header** turns Mesh, Bones, Grid, Trail (the way of the hips on the ground) and Follow (the camera walks along) on and off and shows 1 to 4 views at once. Click a view's name at its bottom left to change it (Perspective, Top, Front, Side...); double click a view to show it big, and again to go back.
- The **playback bar** has first / last frame, one frame back / on, playing backwards, speed and Loop. Keys: Space play / pause, ← → one frame, Home / End.
- **Ctrl+Z** undoes a change of a setting (transform, bones picked by hand, options), **Ctrl+Shift+Z** or **Ctrl+Y** redoes it. Bone picks are forgotten when another character is loaded. Saved files are not part of it.
- **↺ Reset** starts again: *Options Only* puts every setting on the left back to its default (Ctrl+Z brings yours back), *Characters Only* empties the source and the target, *Everything* does both. No file is deleted.
- **Reference Pose**, in the playback bar, stops the animation and stands both characters in their reference pose again; the selection for retargeting stays.
- `Bones` draws the skeletons as lines (source orange, target blue). Characters without a mesh (BVH) are always drawn this way.
- `Mesh` shows or hides the meshes (glTF and FBX characters).
- **Source Transform** and **Target Transform** (category Preview) move, turn and scale a character in the view. With **Save Target Transform** on, the saved animations hold the target as its Target Transform shows it: moved, turned and scaled as a whole, written on the root bone (command line: `--target-location X Y Z`, `--target-rotation X Y Z`, `--target-scale S`, in the target's own units, Y up, +Z forward). After saving, the file is read back and every bone is checked to be where the transform puts it. In an FBX the scale ends up in the bone lengths and the mesh, in a BVH as position keys on every joint, in a GLB as a scale on the root. The source is never saved, so the Source Transform is for viewing only. Not in the Unreal plugin.
- The two characters are shown at the same scale. When their sizes are more than three times apart the files are clearly in different units (metres and centimetres), and each is shown at the same height instead.
- The preview shows exactly what gets exported; the same code computes both.

### When detection is wrong: picking bones by hand

Open **Source Bones** / **Target Bones** and turn on **Pick Bones By Hand**. That character is then retargeted with the bones you choose instead of the detected ones. Turning it on fills in whatever the detection found, so you only change the wrong ones in the drop-downs. The preview is rebuilt on every change.

| Field | Bone to choose |
| --- | --- |
| Pelvis | The hip bone the spine and both legs hang off |
| Chest | The last spine bone, the one the neck and both arms are attached to. Bones between the pelvis and this bone become the spine |
| Head | The head bone (optional). Bones between the chest and the head become the neck |
| Left / Right Upper Arm | The first bone of the arm (the shoulder joint, not the collar bone). Bones between the chest and this bone become the clavicle |
| Left / Right Hand | The wrist bone |
| Left / Right Thigh | The first bone of the leg |
| Left / Right Foot | The ankle bone, or the toe bone if the toes should follow too |

An end bone (hand, foot, chest, head) has to be below its start bone in the hierarchy; otherwise the log names the bone that is the problem, for example `Left Hand 'RightHand' has to be a bone below Left Upper Arm 'LeftArm' in the bone hierarchy`. Fingers are still found by name below the hand bone. Changing a character resets its picks.

## Options

| Option | Default | Description |
| --- | --- | --- |
| Use T Pose | off | Off: the source keeps its reference pose and the target is matched to it. On: both characters are put into a T-pose (arms straight out, legs straight down) before retargeting |
| Exact Bone Alignment | on | For chains with the same number of bones, align every bone to its source bone and copy rotations one to one |
| Match Chain Bone Counts | on | When the same chain has a short extra bone at its end on one side only (an arm that ends at a hand tip, tail at most 25% of the chain length), cut the longer chain so the bone counts match. Skipped when `Enable IK` is on |
| Match Bone Directions Per Frame | on | In every frame, turn the bones of those chains until they point exactly like the source. Needed when the source animation has translation or scale keys on bones, and for a single target bone that stands for several source bones. Skipped when `Enable IK` is on |
| Enable IK | off | IK pass that matches hand and foot positions. Bone directions match less well when on |
| Key All Bones | on | Write keys for bones that do not move too |
| Keep Feet On Floor | on | Each animation is raised or lowered as a whole until the target's feet come as close to the floor as the source's feet do. Feet differ in height and soles in thickness, which would otherwise leave the target hovering or sunk in by a few centimetres. Skipped when IK is on. Not in the Unreal plugin; `--no-floor-match` turns it off. |
| Lock Standing Feet | on | While a foot of the source stands still, the target's foot stands still too, at the same height above the floor. Legs and hips of other proportions would otherwise make it slide by some centimetres. Thighs and shins bend a little for it, which the report tells separately and does not count as an error. Skipped when IK is on. Not in the Unreal plugin; `--no-foot-lock` turns it off. |
| Move Twist And Extra Bones | on | Twist bones and other bones below the pelvis that are in no chain follow the source bone of the same name. Not in the Unreal plugin (there they keep their reference pose); `--no-extra-bones` on the command line |
| Overwrite Existing | on | Replace the results of an earlier run. Off: existing files are kept and the new ones get a number (`Walk_RTG_1.glb`) |
| Verify | on | Read the exported files back and measure the error |
| Samples Per Animation | 12 | Number of poses compared per animation |
| Tolerance Degrees | 1.0 | Anything above this angle is marked FAIL |
| Prefix / Suffix | none / `_RTG` | Text added in front of and behind the resulting names (asked for when exporting) |

## File formats

| Format | Read | Write | Notes |
| --- | --- | --- | --- |
| glTF `.glb` / `.gltf` | yes | yes (`.glb`) | Skeleton, all animations, meshes for display. Writing keeps the target file as it is (meshes, materials, skin) and replaces only its animations |
| BVH `.bvh` | yes | yes | Skeleton and one animation per file, no mesh |
| Motion `.motion.npz` | yes | no | The skeleton-motion format shared by the Actorsmith Studio tools (Vivo VideoMocap writes it, Lissom Motion Refine cleans it): one skeleton, one animation, no mesh. Its Z-up world in metres is turned to Y-up; the file name is the animation's name. Read by `oneclickretarget/io_motion.py` |
| FBX `.fbx` | through Blender | through Blender | Uses [Blender](https://www.blender.org): the copy in the program's `fbx_converter` folder, or an installed one. The program starts it in the background to convert FBX to glTF when reading and glTF to FBX when writing. The first load of a file takes a few seconds; conversions are cached |

Any target can be written in any format, whatever it was loaded from.

FBX is a closed format; reading it reliably needs Autodesk's SDK or a complete reimplementation, and Blender already has one. The built program carries its own copy in the folder `fbx_converter` next to the executable, so FBX works on a computer where Blender is not installed. `python tools/bundle_converter.py` puts it there after a build: it copies the installed Blender without the parts a background conversion never uses (about 630 MB for Blender 3.6) and keeps Blender's licence files; Blender is GPL software and is started as a separate program, see `fbx_converter/ABOUT.txt`. Search order: the environment variable `OCR_BLENDER` (path of a Blender executable), the `fbx_converter` folder, then Blender in its usual install folder. An FBX written this way has been through Blender's importer and exporter: bone orientations follow Blender's conventions and animations start at frame 1. The motion is the same (see the measurements below). A scaled armature object (0.01 on characters built in centimetres) is baked into the bones, the meshes and the keys before writing, because Unreal 5.6 rejects the bind pose of such a file and takes the first frame of the animation as the reference pose instead. All FBX code lives in `oneclickretarget/io_fbx.py`.

An exported FBX (a Character Creator character, 101 bones, 11 skinned meshes, walk with root motion) was opened headless in **Unreal 5.6** and **Maya 2023** and compared with this program's own reading of the file on every frame. Unreal, whole file as a new character: reference pose is the T-pose, bone positions within 0.006 cm. Unreal, animation only onto the skeleton of the original character file: within 0.008 cm. Maya: joints within 0.003 cm and skinned vertices within 0.003 cm. Maya prints import errors the original file does not ("already connected to a skinCluster" for four meshes); the result is still correct. Not looked at on screen in either program.

Conventions: the program works with Y up, the character facing +Z. A file that uses Z as its up axis is stood upright automatically, and a character whose bone names (`left` / `right`, `_l` / `_r`, `.L` / `.R`) show that it faces the other way is turned around. Neither changes the exported data: files are written in their own space. One exception: some FBX files (Character Creator characters, for example) come out of Blender with the skeleton's reference pose lying on its back while the mesh stands upright, because the bind pose stored in the file disagrees with its own bones. The program notices that the mesh only fits the bones once they are stood up, turns the reference pose upright and re-binds the mesh to it; exported files carry the corrected pose. The log says so when it happens. If Blender cannot write the materials of an FBX (a missing texture file, for example), the file is read without materials.

## Reading the result log

```
Verified 4 animations (measured on the files read back from disk).
Error on the 19 measured chains (17 bone by bone, 2 at their ends): mean 0.000 deg, max 0.005 deg (tolerance 1.00 deg).
VERDICT: every measured chain follows the source within the tolerance.
   ok  LeftArm                  <- LeftArm                  mean   0.000  max   0.004
   ok  Neck                     <- Neck                     mean   0.000  max   0.000
   ok  Spine                    <- Spine                    mean   0.000  max   0.000  (ends)
```

- Lines without a marker: chains with **the same number of bones** on source and target. The direction of every single bone was compared with the source.
- `(ends)`: chains with **a different number of bones, or a single bone**. There is no partner to compare directions with, so the first and the last bone of the chain are checked to **rotate exactly as far** as on the source over the animation. The bones in between have nothing to be compared with. If the target chain is a single bone, it is compared with the first source bone.
- `ok` / `FAIL`: whether the chain is within the tolerance. The VERDICT is made from all measured chains.
- `Chain 'LeftArm': target has 4 bones, source has 3. The target chain now ends at ...`: Match Chain Bone Counts cut the longer chain; the bone that was cut off keeps its own pose.
- `Unmapped`: target chains that **do not move** because the source has no matching chain (a source without finger bones, a target with fingers).
- `... points 79 degrees away from the source bone ...`: while putting the target into the source's pose, a bone was so far off its partner that it is probably not the same body part. It was left alone. Check the detected bones.

**What the measurement does and does not tell you.** It is made on the exported files after reading them back, so it covers the whole path including writing. It tells you the result follows the source *for the chains that were detected*. It cannot tell you that the chains were detected correctly: if the program took a face bone for the head, the "head" still follows the source and is reported as ok. Look at the preview before exporting.

## Measured results

Sample characters from `samples/` (made by `tools/make_sample_rigs.py`), all four animations, 12 poses per animation, measured on the files read back from disk:

| Source → Target | Written as | Chains measured | Largest error |
| --- | --- | --- | --- |
| alpha → beta | GLB | 17 bone by bone + 2 ends | 0.005 deg |
| alpha → beta | FBX (through Blender 3.6) | 17 bone by bone + 2 ends | 0.005 deg |
| alpha → beta | BVH | 17 bone by bone + 2 ends | under 0.02 deg |
| alpha → gamma | BVH | 7 bone by bone + 2 ends | 0.004 deg |
| gamma → beta | GLB | 7 bone by bone + 2 ends, 10 finger chains unmapped | 0.000 deg |
| alpha → beta, Match Bone Directions Per Frame off | GLB | 17 + 2 | **6.602 deg, FAIL** (left arm: the `Stretch` animation moves the forearm bone; neck 3.9 deg: one target neck bone for two source bones) |
| alpha → beta, Match Chain Bone Counts off | GLB | 7 bone by bone + 12 ends | 0.007 deg (the ten finger chains can no longer be compared bone by bone) |
| alpha → Blender human meta-rig (159 bones), head picked by hand | FBX | 7 bone by bone + 3 ends | 0.004 deg |
| alpha → beta, Enable IK on | GLB | 7 bone by bone + 12 ends | **14.058 deg, FAIL** on bone directions (left arm 14.1, legs 4.2, neck 3.9, right arm 0.8). This is what IK trades away |

- alpha: A-pose, metres, Unreal style names, root bone, 5 spine bones, 2 neck bones, fingers.
- beta: T-pose, centimetres, different names, no root bone, 3 spine bones, 1 neck bone, fingers with an extra tip bone.
- gamma: BVH, meaningless bone names (`node_07`), 4 spine bones, no fingers.

Checked independently in Blender 3.6: the source and the exported GLB and FBX files were imported, Blender evaluated both animations, and the world space directions of nine matching bone pairs (arms, legs, foot, neck, finger, clavicle) were compared on every frame of `Walk`, `Squat` and `Stretch`. Largest difference: 0.0000 deg. The pelvis travelled 150.09 cm for a 1.4 m walk, which is the leg length ratio of the two characters (1.072).

What `Enable IK` buys on the same pair: without IK, hands and feet end up as far as 3.4 cm (`Squat`), 2.0 cm (`Walk`), 1.9 cm (`Stretch`) and 0.2 cm (`Wave`) from where the source has them, measured from the shoulder or hip and scaled by limb length (beta is about 188 cm tall). With IK on they are on the spot whenever the limb can reach it. The 14 degrees on the left arm come from `Stretch`, which moves the forearm bone itself; the hand follows that, so the arm has to bend differently.

On the Blender meta-rig, the one skeleton above that was not made for this program, automatic detection found the pelvis, spine, clavicles, arms and legs, but took the `face` bone for the head (no bone in it is called "head") and found no fingers (they hang off palm bones, not off the hand). The head was fixed by picking it by hand.

Besides the chains, the verification compares the **body as a whole**: a frame built from the hips (right to left) and the spine (pelvis to chest) on the source and on the result. Bone directions can agree while the whole body faces the other way; this measure catches that, and the report warns above 45 degrees. Over the 74 pairs of free characters below the largest value is 27.8 degrees (BVH dancer onto the cartoon robot, whose hips and spine are built differently); pairs of similar rigs stay under 5 degrees. The comparison is made in the program's working space, where a character that faces backwards in its file has been turned around; exported files keep their own space.

### Free characters from the web

Fourteen free sample files with different bone structures were downloaded (three.js examples, Khronos glTF sample assets, pixiv three-vrm, Babylon.js assets) and every source was retargeted to every target, exported and measured on the files read back: **74 pairs, all within tolerance, largest error 0.58 deg.**

| File | Rig | Result |
|---|---|---|
| `Xbot.glb`, `Soldier.glb`, `Michelle.glb`, `Samba Dancing.fbx` | Mixamo (Soldier faces backwards in its file) | source and target, fine |
| `HVGirl.glb` | Mixamo with three fingers, reference pose with arms down and curled fingers | fine |
| `readyplayer.me.glb` | Ready Player Me, reference pose with arms down | fine as a target (it has no animation) |
| `VRM1_Constraint_Twist_Sample.vrm` (renamed `.glb`) | VRM / VRoid, 167 bones with aim, roll and cloth helper chains | fine as a target; roll and aim helper bones follow their constraints, hair and cloth (spring bones) stay rigid |
| `CesiumMan.glb`, `RiggedFigure.glb` | 21 bones, no fingers, no collar bones | fine |
| `pirouette.bvh` | Poser style BVH: hips at the origin, a "buttock" bone above each thigh | fine |
| `RobotExpressive.glb` | cartoon robot: stub shoulders, forearm and hand in one bone, feet on separate IK bones outside the legs | arms, spine and head follow; **the feet do not** (they are not part of the leg hierarchy) |
| `BrainStem.glb` | robot with one arm of two bones and one of three | **not recognised automatically** |
| `Fox.glb` | quadruped | **not supported** (bipeds only) |
| `kira.glb` | upper body with a single arm | **not supported** (not a whole character) |

What these files changed in the program, all beyond what the Unreal plugin does:

- Pose alignment went from a limit of 60 degrees (the plugin's) to 150: a reference pose with the arms down is 60 to 90 degrees from a T-pose, curled fingers more. The log lists the chains that were turned more than 60 degrees.
- A hand is the bone several chains *of similar length* spread from. A shoulder carrying helper chains next to the arm (VRM) is no longer taken for the hand.
- A short stub above the thigh (BVH "buttock") or above a two-bone arm is kept out of the leg / treated as the collar bone.
- A reference pose that does not stand on the floor (BVH: hips at the origin) is lifted to the floor before pelvis heights are compared. Before, such a source left the target floating one leg length above the ground.
- VRM files (`.vrm`, read like GLB) describe helper bones that follow other bones: sleeves that aim along the arm, twist bones that take half of the wrist's roll (`VRMC_node_constraint`). These constraints are applied after retargeting and baked into the exported keys, with **Move Twist And Extra Bones** on. Spring bones (hair, skirts) are physics and are not simulated: they stay rigid on their parent.
- The tip of a BVH branch (End Site) has no rotation of its own and is no longer measured by the verification.
- Characters more than 1.67 times apart in size are shown at the same height in the preview.

### Unreal mannequins (Manny and Quinn, UE 5.6)

Six mannequin animations (`MM_Idle`, `MF_Unarmed_Jog_Fwd`, `MM_Attack_01`, `MM_Death_Front_01`, `MF_Pistol_Walk_Left`, `MM_Rifle_Jump_Start`) were exported from Unreal as FBX and read through Blender 3.6. The skeletal meshes themselves could not be exported without a visible editor, so **Quinn was a skeleton without a mesh**, written as GLB from the reference pose the engine reports for `SKM_Quinn_Simple`. The engine was also asked for the pose of every bone on every frame, for Manny and for Quinn, as a reference.

- **Reading**: the 89 bones of the FBX files, as read by this program, sit within 0.0004 cm of the engine's own poses on every frame.
- **Detection**: all 20 chains were found correctly on both, without picking anything by hand (spine_01 to spine_05, neck_01 and neck_02, head, clavicles, arms, legs down to the ball, five fingers per hand starting at the metacarpal).
- **Manny → Quinn, six animations**: 0.001 deg largest error as GLB, 0.004 deg as FBX.
- **Manny → beta** (different names, 3 spine bones, 1 neck bone): 0.175 deg. **Manny → gamma** (BVH, no fingers): 0.175 deg. **alpha → Quinn**: 0.007 deg.
- **Manny → beta with Enable IK**: 14.150 deg on bone directions, FAIL, as expected with IK.
- **Against the engine playing the same animation on Quinn** (Manny and Quinn share a skeleton, so the engine needs no retargeting for this): for `MF_Unarmed_Jog_Fwd` every bone of the exported file is within 0.17 cm and 0.001 deg of the engine's pose on all 54 frames. For the `MM_` animations the body bones are at most 3.3 cm (`MM_Idle`, `MM_Death_Front_01`) to 4.2 cm (`MM_Attack_01`) away, of which about 2.8 cm is the pelvis height explained below, and at most 1.9 to 5.4 deg off; the fingers differ by 6 deg on average, 15 deg at most. The rotation difference is intended: Manny's and Quinn's bone offsets point in slightly different directions, the engine copies the bone rotations as they are, and this program (like the plugin) turns the bones so that they point where the source's bones point.

What this showed about Unreal files:

- An animation FBX from Unreal carries the rest pose of the shared skeleton asset, not of the character the animation was made for. For the `MM_` animations that puts Quinn's pelvis about 2.8 cm lower than the engine does. Use the character's mesh FBX as the source and add the animation files to it to avoid this.
- Unreal writes one extra frame at the end of an FBX animation, a copy of the last one (Blender shows the same). It is kept.
- **Twist bones** (`upperarm_twist_01_l`, ...) and other bones that are in no chain follow the source bone of the same name (option *Move Twist And Extra Bones*, on by default; the plugin's retargeter leaves them in their reference pose). Each one takes over what its source bone turned on top of its parent. Measured on `MM_Attack_01`, which animates them by up to 78 deg: the largest difference to the engine's twist bones went from 77.9 deg to 5.4 deg, which is the difference of the arm bone they hang on. Bones whose name does not exist on the source still keep their reference pose. Animations that do not animate the twist bones (`MM_Idle`) now show the 1.5 to 2.7 deg by which Manny's own rest pose differs from the rest pose stored in the animation file, for the same reason as the pelvis offset above.
- IK helper bones are pinned to the hands and feet. Where an animation moves them on their own (`ik_hand_gun` in `MM_Attack_01`), that motion is not kept.

What was **not** tested: characters with a mesh from Unreal, and other real production characters.

## The limits of "exactly the same"

- **Chains with the same number of bones** (most arms, legs and fingers) match the source bone directions to within a few thousandths of a degree.
- **Chains with different bone counts** (a spine of 3 vs. 5 bones) take the source rotation at the same relative position along the chain. The first and the last bone rotate exactly like the source, so chest and head point the same way, but the curve of the spine in between can differ.
- When **the target chain is a single bone and the source chain has several** (two neck bones onto one), and the chain that follows (the head) exists on both sides, the direction from "neck start" to "head start" is matched to the source in every frame.
- If the characters have **different proportions**, the absolute positions of hands and feet differ even when the directions match. A character with shorter arms reaches less far in the same pose. Turn on `Enable IK` if hand and foot positions matter more.
- Pelvis height and travel distance are scaled by the ratio of the leg lengths.
- Parts the source does not have stay `Unmapped` and keep their pose.
- Skeletons that are not shaped like a biped (quadrupeds, creatures), or that carry large extra bone branches such as wings or tails, can fail the automatic setup or be detected wrongly. Check the preview, and pick the bones by hand if needed.
- Both characters are assumed to stand upright in their reference pose.

## Differences from the Unreal plugin

| | Unreal plugin | This program |
| --- | --- | --- |
| Retarget math | The engine's IK Retargeter (FK chains op, pelvis op, root motion op) | Written from scratch: world space rotation transfer relative to the aligned retarget poses. Results are close to, but not identical with, the plugin's |
| IK (hand and foot positions) | `Enable IK` runs the engine's full body IK: goals at hands and feet, and the solver may also move the spine and clavicles to reach them | `Enable IK` is a two-bone solver per arm and leg. The goal is placed the way the engine places it (the source's offset from the start of the limb, scaled by limb length); upper and lower limb are turned to reach it, the knee or elbow keeps its bending plane, the hand or foot keeps its orientation. **The spine and clavicles are not pulled along**, so a goal out of reach stays out of reach. A full body solver like the engine's was not rebuilt |
| Known skeletons | The engine recognises UE mannequins, Mixamo and others by name first; the hierarchy search is the fallback | Only the hierarchy search (ported from the plugin), plus one addition: a bone named `toe` / `ball` wins over a heel helper bone |
| Pose alignment of chains with different bone counts | The engine's auto-align | Each target bone is lined up with the source bone at the same place along the chain |
| Per-frame direction pass | A second pass over the exported animation; the preview does not show it | Part of the transfer itself, so the preview and the export are the same |
| Pelvis translation | Scaled by the engine's pelvis op | Scaled by leg length (thigh + shin) |
| Root motion | Root motion op; generates root motion from the pelvis when the source has no root bone | Same behaviour, own code: a root bone above the pelvis follows the source's root bone; when the source has none, the target's root follows its pelvis along the ground and turns with it |
| IK helper bones (`ik_foot_l`, ...) | Pinned to the bones the engine's template lists | Pinned by name: a bone called `ik_X` follows the bone called `X` (`ik_hand_gun` follows `hand_r`) |
| Feet kept flat by the engine's templates | For known skeletons | Not available; feet are aligned to the source like any other bone |
| Curves, morph targets, montages, notifies | Carried over by the engine | Bone animation only |
| Verification | On the exported animation assets | On the exported files after reading them back |
| File formats | Unreal assets | glTF, GLB, BVH; FBX through Blender |
| Viewport transforms for the two characters | `Source Transform` / `Target Transform` | The same, plus an orbit camera |
| Output options | Overwrite Existing, Keep Retarget Assets, Save Assets, Include Referenced Assets | Overwrite Existing works the same. The other three are about Unreal assets (the generated IK Rig / Retargeter assets, saving packages, montages that reference sequences) and have nothing to act on here: there are no such assets, and files are always written to disk |

## Command line

The same job without the window:

```
python -m oneclickretarget SOURCE TARGET -o OUTPUT_FOLDER [--format glb|bvh|fbx] [--animations Walk Wave] [--prefix P] [--suffix S] [--ik] [--t-pose] [--no-overwrite]
python -m oneclickretarget SOURCE TARGET --info
python -m oneclickretarget SOURCE TARGET -o OUT --target-bones head=spine.006 left_foot=toe.L right_foot=toe.R
python -m oneclickretarget --help
```

`--info` prints the detected chains of both characters and stops. `--source-bones` / `--target-bones` pick bones by hand; keys that are not given are filled from detection.

From Python:

```python
from oneclickretarget.formats import load_character
from oneclickretarget.session import Session

session = Session()
session.source = load_character("samples/alpha.glb")
session.target = load_character("samples/beta.glb")
report = session.export(session.source.animations, "Retargeted")
print(report.to_string(session.options.tolerance_degrees))
```

## How it works

1. Both files are read into the same form: a bone hierarchy with a reference pose, and animations as local transforms per frame.
2. The pelvis, spine, neck, head, clavicles, arms and legs of each character are found from the shape of its bone hierarchy (which bone has a branch rising up and two hanging down, which branches reach far out to the side, and so on), or built from the bones picked by hand. Fingers are found by name (thumb / index / middle / ring / pinky) below the hand.
3. Chains are mapped by **exact name only**: `LeftArm` to `LeftArm`.
4. The target's retarget pose is turned until every mapped chain points like the source's. This is where the difference between an A-pose and a T-pose disappears.
5. For every frame, each source bone's world space rotation since its retarget pose is applied to the matching target bone. Chains with equal bone counts copy bone by bone; others take the rotation at the same relative position along the chain. The pelvis moves like the source's, scaled by leg length. With `Enable IK`, arms and legs are then solved onto their goals.
6. The result is written, read back, and the difference in bone directions between source and result is measured.

Code map: `characterizer.py` (step 2), `retarget.py` (steps 3 to 5), `verify.py` (step 6), `io_gltf.py` / `io_bvh.py` / `io_fbx.py` / `io_motion.py` (files), `session.py` (the whole job), `app.py` and `viewport.py` (window), `cli.py` (command line).

## Development

```
.venv\Scripts\pip install -r requirements-dev.txt
.venv\Scripts\python -m pytest tests                  (69 tests: math, detection, pose alignment, transfer, IK, root motion, error metric, files, window)
.venv\Scripts\python tools\make_sample_rigs.py        (regenerates samples/)
.venv\Scripts\python -m PyInstaller OneClickRetarget.spec --noconfirm
.venv\Scripts\python tools\bundle_converter.py
.venv\Scripts\python tools\make_release.py
```

The last three lines build `dist/OneClickRetarget/OneClickRetarget.exe`, copy the FBX converter next to it and pack everything into `dist/OneClickRetarget-<version>-win64.zip` and `dist/OneClickRetarget-<version>-Setup.exe`, the two files a release offers for download. The setup program is `tools/installer.cs`, compiled with the C# compiler that is part of Windows.

## License

MIT License. Free to use, modify and distribute; see [LICENSE](LICENSE) for details. The sample characters in `samples/` are generated by this repository's own script and are covered by the same license. The release zip also contains a copy of Blender in `fbx_converter/`, a separate program under the GNU GPL with its own licence files in that folder; the MIT license covers this repository's code, not that copy.
