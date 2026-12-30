# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

"""Dataset loader for NPZ, GLB, FBX, and BVH motion capture files."""

import os

from ai4animation.Data.Motion import Motion


class Dataset:
    def __init__(self, directory, modules=None, operation=None, max_files=None):
        self.Directory = directory if isinstance(directory, list) else [directory]
        self.Modules = modules
        self.Operation = operation
        self.Pool = []
        extensions = (".npz", ".glb", ".fbx", ".bvh")
        candidates = {}
        for dir in self.Directory:
            for root, _dirs, files in os.walk(dir):
                for file in sorted(files):
                    stem, extension = os.path.splitext(file)
                    extension = extension.lower()
                    if extension not in extensions:
                        continue
                    path = os.path.join(root, file)
                    key = os.path.normcase(os.path.join(root, stem))
                    # Prefer an existing NPZ over its source to avoid duplicates.
                    if extension == ".npz" or key not in candidates:
                        candidates[key] = path
        for path in sorted(candidates.values()):
            if max_files is not None and len(self.Pool) >= max_files:
                break
            self.Pool.append(path)
        self.Pool.sort()
        self.Filter()

    def GetName(self, file):
        return os.path.splitext(os.path.basename(file))[0]

    def GetMotionIndex(self, motion):
        if motion.Name in self.NameToIndex:
            return self.NameToIndex[motion.Name]
        else:
            return None

    def LoadMotion(self, index):
        loaders = {
            ".npz": Motion.Load,
            ".glb": Motion.LoadFromGLB,
            ".fbx": Motion.LoadFromFBX,
            ".bvh": Motion.LoadFromBVH,
        }
        path = self.Files[index]
        extension = os.path.splitext(path)[1].lower()
        motion = loaders[extension](path, operation=self.Operation)
        if self.Modules is not None:
            motion.AddModules(self.Modules)
        return motion

    def Filter(self, id=None):
        self.Files = []
        for item in self.Pool:
            if id is None or id in self.GetName(item):
                self.Files.append(item)
        self.NameToIndex = {}
        for i in range(len(self.Files)):
            self.NameToIndex[self.GetName(self.Files[i])] = i

    def __len__(self):
        return len(self.Files)
