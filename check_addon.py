import addon_utils
import bpy

print("ENABLED:", [n for n in bpy.context.preferences.addons.keys() if "smpl" in n.lower()])
print("INSTALLED:", [m.__name__ for m in addon_utils.modules() if "smpl" in m.__name__.lower()])
for group in dir(bpy.ops):
    for name in dir(getattr(bpy.ops, group)):
        if "smpl" in name.lower():
            print("OPERATOR:", f"bpy.ops.{group}.{name}")
