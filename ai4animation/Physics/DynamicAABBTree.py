# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

"""Dependency-free dynamic AABB tree for three-dimensional broadphase queries."""

import heapq
import math

_NULL = -1


def _Bounds(minimum, maximum):
    minimum = tuple(float(value) for value in minimum)
    maximum = tuple(float(value) for value in maximum)
    if len(minimum) != 3 or len(maximum) != 3:
        raise ValueError("AABB bounds must contain three values.")
    if any(
        not math.isfinite(minimum[axis])
        or not math.isfinite(maximum[axis])
        or minimum[axis] > maximum[axis]
        for axis in range(3)
    ):
        raise ValueError("AABB bounds must be finite and ordered.")
    return minimum, maximum


def _Combine(first_min, first_max, second_min, second_max):
    return (
        tuple(min(first_min[axis], second_min[axis]) for axis in range(3)),
        tuple(max(first_max[axis], second_max[axis]) for axis in range(3)),
    )


def _Contains(outer_min, outer_max, inner_min, inner_max):
    return all(
        outer_min[axis] <= inner_min[axis] and inner_max[axis] <= outer_max[axis]
        for axis in range(3)
    )


def _Overlaps(first_min, first_max, second_min, second_max):
    return all(
        first_max[axis] >= second_min[axis] and second_max[axis] >= first_min[axis]
        for axis in range(3)
    )


def _SurfaceArea(minimum, maximum):
    extent = tuple(maximum[axis] - minimum[axis] for axis in range(3))
    return 2.0 * (extent[0] * extent[1] + extent[1] * extent[2] + extent[2] * extent[0])


def _RayEntry(minimum, maximum, origin, direction, max_distance):
    enter, leave = 0.0, max_distance
    for axis in range(3):
        value = direction[axis]
        if abs(value) < 1e-12:
            if origin[axis] < minimum[axis] or origin[axis] > maximum[axis]:
                return None
            continue
        inverse = 1.0 / value
        near = (minimum[axis] - origin[axis]) * inverse
        far = (maximum[axis] - origin[axis]) * inverse
        if near > far:
            near, far = far, near
        enter = max(enter, near)
        leave = min(leave, far)
        if enter > leave:
            return None
    return enter if leave >= 0.0 and enter <= max_distance else None


class _Node:
    __slots__ = (
        "Minimum",
        "Maximum",
        "Parent",
        "First",
        "Second",
        "Height",
        "UserData",
        "Next",
        "TightCenter",
    )

    def __init__(self):
        self.Minimum = None
        self.Maximum = None
        self.Parent = _NULL
        self.First = _NULL
        self.Second = _NULL
        self.Height = -1
        self.UserData = None
        self.Next = _NULL
        self.TightCenter = None

    @property
    def IsLeaf(self):
        return self.First == _NULL


class DynamicAABBTree:
    """Balanced tree of fat AABBs keyed by opaque user data."""

    def __init__(self, margin=0.1, prediction=2.0):
        self.Margin = float(margin)
        self.Prediction = float(prediction)
        if not math.isfinite(self.Margin) or self.Margin < 0.0:
            raise ValueError("AABB margin must be finite and nonnegative.")
        if not math.isfinite(self.Prediction) or self.Prediction < 0.0:
            raise ValueError("AABB prediction must be finite and nonnegative.")
        self._root = _NULL
        self._nodes = []
        self._free = _NULL
        self._count = 0

    def __len__(self):
        return self._count

    def CreateProxy(self, minimum, maximum, user_data):
        minimum, maximum = _Bounds(minimum, maximum)
        proxy = self._AllocateNode()
        node = self._nodes[proxy]
        node.Minimum, node.Maximum = self._Fatten(minimum, maximum)
        node.TightCenter = tuple(
            0.5 * (minimum[axis] + maximum[axis]) for axis in range(3)
        )
        node.UserData = user_data
        node.Height = 0
        self._InsertLeaf(proxy)
        self._count += 1
        return proxy

    def DestroyProxy(self, proxy):
        node = self._GetProxy(proxy)
        if not node.IsLeaf:
            raise ValueError("Only leaf proxies can be destroyed.")
        self._RemoveLeaf(proxy)
        self._FreeNode(proxy)
        self._count -= 1

    def MoveProxy(self, proxy, minimum, maximum):
        node = self._GetProxy(proxy)
        minimum, maximum = _Bounds(minimum, maximum)
        center = tuple(0.5 * (minimum[i] + maximum[i]) for i in range(3))
        if _Contains(node.Minimum, node.Maximum, minimum, maximum):
            node.TightCenter = center
            return False

        displacement = tuple(center[axis] - node.TightCenter[axis] for axis in range(3))
        self._RemoveLeaf(proxy)
        node.Minimum, node.Maximum = self._Fatten(minimum, maximum, displacement)
        node.TightCenter = center
        self._InsertLeaf(proxy)
        return True

    def GetFatBounds(self, proxy):
        node = self._GetProxy(proxy)
        return node.Minimum, node.Maximum

    def QueryAABB(self, minimum, maximum):
        minimum, maximum = _Bounds(minimum, maximum)
        if self._root == _NULL:
            return
        stack = [self._root]
        while stack:
            index = stack.pop()
            node = self._nodes[index]
            if not _Overlaps(node.Minimum, node.Maximum, minimum, maximum):
                continue
            if node.IsLeaf:
                yield node.UserData
            else:
                stack.append(node.Second)
                stack.append(node.First)

    def QueryRay(self, origin, direction, max_distance=math.inf):
        origin = tuple(float(value) for value in origin)
        direction = tuple(float(value) for value in direction)
        max_distance = float(max_distance)
        if len(origin) != 3 or len(direction) != 3:
            raise ValueError("Ray vectors must contain three values.")
        if any(not math.isfinite(value) for value in origin + direction):
            raise ValueError("Ray vectors must be finite.")
        if math.isnan(max_distance) or max_distance < 0.0:
            raise ValueError("Maximum ray distance must be nonnegative.")
        if self._root == _NULL:
            return
        entry = _RayEntry(
            self._nodes[self._root].Minimum,
            self._nodes[self._root].Maximum,
            origin,
            direction,
            max_distance,
        )
        if entry is None:
            return
        queue = [(entry, self._root)]
        while queue:
            entry, index = heapq.heappop(queue)
            node = self._nodes[index]
            if node.IsLeaf:
                yield entry, node.UserData
                continue
            for child_index in (node.First, node.Second):
                child = self._nodes[child_index]
                child_entry = _RayEntry(
                    child.Minimum,
                    child.Maximum,
                    origin,
                    direction,
                    max_distance,
                )
                if child_entry is not None:
                    heapq.heappush(queue, (child_entry, child_index))

    def Validate(self):
        """Raise AssertionError if any structural invariant is violated."""
        active = set()

        def Visit(index, parent):
            node = self._nodes[index]
            assert node.Height >= 0
            assert node.Parent == parent
            assert index not in active
            active.add(index)
            if node.IsLeaf:
                assert node.Second == _NULL
                assert node.Height == 0
                assert node.UserData is not None
                return 0, node.Minimum, node.Maximum
            assert node.UserData is None
            assert node.First != _NULL and node.Second != _NULL
            first_height, first_min, first_max = Visit(node.First, index)
            second_height, second_min, second_max = Visit(node.Second, index)
            minimum, maximum = _Combine(first_min, first_max, second_min, second_max)
            assert node.Height == 1 + max(first_height, second_height)
            assert node.Minimum == minimum and node.Maximum == maximum
            return node.Height, minimum, maximum

        if self._root == _NULL:
            assert self._count == 0
        else:
            assert self._nodes[self._root].Parent == _NULL
            Visit(self._root, _NULL)
            assert sum(self._nodes[index].IsLeaf for index in active) == self._count

        free = set()
        index = self._free
        while index != _NULL:
            assert index not in free and index not in active
            free.add(index)
            assert self._nodes[index].Height == -1
            index = self._nodes[index].Next
        assert active | free == set(range(len(self._nodes)))
        return True

    def _GetProxy(self, proxy):
        if (
            not isinstance(proxy, int)
            or proxy < 0
            or proxy >= len(self._nodes)
            or self._nodes[proxy].Height < 0
        ):
            raise ValueError("Invalid AABB tree proxy.")
        return self._nodes[proxy]

    def _AllocateNode(self):
        if self._free != _NULL:
            index = self._free
            node = self._nodes[index]
            self._free = node.Next
            node.Next = _NULL
            return index
        self._nodes.append(_Node())
        return len(self._nodes) - 1

    def _FreeNode(self, index):
        node = self._nodes[index]
        node.Minimum = None
        node.Maximum = None
        node.Parent = _NULL
        node.First = _NULL
        node.Second = _NULL
        node.Height = -1
        node.UserData = None
        node.TightCenter = None
        node.Next = self._free
        self._free = index

    def _Fatten(self, minimum, maximum, displacement=(0.0, 0.0, 0.0)):
        fat_min = [minimum[axis] - self.Margin for axis in range(3)]
        fat_max = [maximum[axis] + self.Margin for axis in range(3)]
        for axis in range(3):
            predicted = self.Prediction * displacement[axis]
            if predicted < 0.0:
                fat_min[axis] += predicted
            else:
                fat_max[axis] += predicted
        return tuple(fat_min), tuple(fat_max)

    def _InsertLeaf(self, leaf):
        if self._root == _NULL:
            self._root = leaf
            self._nodes[leaf].Parent = _NULL
            return

        leaf_node = self._nodes[leaf]
        index = self._root
        while not self._nodes[index].IsLeaf:
            node = self._nodes[index]
            combined_min, combined_max = _Combine(
                node.Minimum,
                node.Maximum,
                leaf_node.Minimum,
                leaf_node.Maximum,
            )
            combined_area = _SurfaceArea(combined_min, combined_max)
            area = _SurfaceArea(node.Minimum, node.Maximum)
            direct_cost = 2.0 * combined_area
            inheritance = 2.0 * (combined_area - area)
            first_cost = self._InsertionCost(node.First, leaf_node, inheritance)
            second_cost = self._InsertionCost(node.Second, leaf_node, inheritance)
            if direct_cost < first_cost and direct_cost < second_cost:
                break
            index = node.First if first_cost < second_cost else node.Second

        sibling = index
        old_parent = self._nodes[sibling].Parent
        new_parent = self._AllocateNode()
        parent_node = self._nodes[new_parent]
        parent_node.Parent = old_parent
        parent_node.Minimum, parent_node.Maximum = _Combine(
            leaf_node.Minimum,
            leaf_node.Maximum,
            self._nodes[sibling].Minimum,
            self._nodes[sibling].Maximum,
        )
        parent_node.Height = self._nodes[sibling].Height + 1
        parent_node.First = sibling
        parent_node.Second = leaf
        parent_node.UserData = None
        self._nodes[sibling].Parent = new_parent
        leaf_node.Parent = new_parent

        if old_parent == _NULL:
            self._root = new_parent
        else:
            old_parent_node = self._nodes[old_parent]
            if old_parent_node.First == sibling:
                old_parent_node.First = new_parent
            else:
                old_parent_node.Second = new_parent

        self._RefitFrom(new_parent)

    def _InsertionCost(self, index, leaf, inheritance):
        node = self._nodes[index]
        combined_min, combined_max = _Combine(
            node.Minimum, node.Maximum, leaf.Minimum, leaf.Maximum
        )
        combined_area = _SurfaceArea(combined_min, combined_max)
        if node.IsLeaf:
            return combined_area + inheritance
        return combined_area - _SurfaceArea(node.Minimum, node.Maximum) + inheritance

    def _RemoveLeaf(self, leaf):
        if leaf == self._root:
            self._root = _NULL
            self._nodes[leaf].Parent = _NULL
            return

        parent = self._nodes[leaf].Parent
        grandparent = self._nodes[parent].Parent
        parent_node = self._nodes[parent]
        sibling = parent_node.Second if parent_node.First == leaf else parent_node.First
        if grandparent != _NULL:
            grandparent_node = self._nodes[grandparent]
            if grandparent_node.First == parent:
                grandparent_node.First = sibling
            else:
                grandparent_node.Second = sibling
            self._nodes[sibling].Parent = grandparent
            self._FreeNode(parent)
            self._RefitFrom(grandparent)
        else:
            self._root = sibling
            self._nodes[sibling].Parent = _NULL
            self._FreeNode(parent)
        self._nodes[leaf].Parent = _NULL

    def _RefitFrom(self, index):
        while index != _NULL:
            index = self._Balance(index)
            node = self._nodes[index]
            first = self._nodes[node.First]
            second = self._nodes[node.Second]
            node.Height = 1 + max(first.Height, second.Height)
            node.Minimum, node.Maximum = _Combine(
                first.Minimum, first.Maximum, second.Minimum, second.Maximum
            )
            index = node.Parent

    def _Balance(self, index):
        first_node = self._nodes[index]
        if first_node.IsLeaf or first_node.Height < 2:
            return index
        second_index, third_index = first_node.First, first_node.Second
        second_node = self._nodes[second_index]
        third_node = self._nodes[third_index]
        balance = third_node.Height - second_node.Height

        if balance > 1:
            fourth_index, fifth_index = third_node.First, third_node.Second
            fourth_node = self._nodes[fourth_index]
            fifth_node = self._nodes[fifth_index]
            third_node.First = index
            third_node.Parent = first_node.Parent
            first_node.Parent = third_index
            self._ReplaceParentChild(third_node.Parent, index, third_index)
            if fourth_node.Height > fifth_node.Height:
                third_node.Second = fourth_index
                first_node.Second = fifth_index
                fifth_node.Parent = index
                fourth_node.Parent = third_index
            else:
                third_node.Second = fifth_index
                first_node.Second = fourth_index
                fourth_node.Parent = index
                fifth_node.Parent = third_index
            self._UpdateNode(index)
            self._UpdateNode(third_index)
            return third_index

        if balance < -1:
            fourth_index, fifth_index = second_node.First, second_node.Second
            fourth_node = self._nodes[fourth_index]
            fifth_node = self._nodes[fifth_index]
            second_node.First = index
            second_node.Parent = first_node.Parent
            first_node.Parent = second_index
            self._ReplaceParentChild(second_node.Parent, index, second_index)
            if fourth_node.Height > fifth_node.Height:
                second_node.Second = fourth_index
                first_node.First = fifth_index
                fifth_node.Parent = index
                fourth_node.Parent = second_index
            else:
                second_node.Second = fifth_index
                first_node.First = fourth_index
                fourth_node.Parent = index
                fifth_node.Parent = second_index
            self._UpdateNode(index)
            self._UpdateNode(second_index)
            return second_index

        return index

    def _ReplaceParentChild(self, parent, old_child, new_child):
        if parent == _NULL:
            self._root = new_child
            return
        parent_node = self._nodes[parent]
        if parent_node.First == old_child:
            parent_node.First = new_child
        else:
            assert parent_node.Second == old_child
            parent_node.Second = new_child

    def _UpdateNode(self, index):
        node = self._nodes[index]
        first = self._nodes[node.First]
        second = self._nodes[node.Second]
        node.Height = 1 + max(first.Height, second.Height)
        node.Minimum, node.Maximum = _Combine(
            first.Minimum, first.Maximum, second.Minimum, second.Maximum
        )
