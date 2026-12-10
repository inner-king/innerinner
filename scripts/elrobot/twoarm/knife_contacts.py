# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The knife's contacts at the collider level, per physics step (coder 2, 2026-11-14; the code lead's review of (a2)).

OmniGibson's contact list gives each contact by rigid body, and the knife is one body with three collision meshes (blade, bolster, handle), so the
body cannot tell the blade from the bolster or the handle. PhysX's contact report gives each contact's two colliders and their bodies, which the
cutting rule's BladeContactMonitor reads the same way (simfoundry/cutting/rule.py). This class keeps the knife's contacts from those report headers
and their data, per physics step, without the simulator: the runner subscribes to the two PhysX events and passes each callback's headers and data
in, and reads the rows after the run. Pure: no simulator import.
"""


class KnifeContactLog:
    """The knife's contacts with anything else, by physics step, from PhysX contact-report callbacks.

    Args:
        knife_colliders (dict): collider path id -> collider prim path, for the knife's collision meshes.
        dt (float): the physics step [s] that each contact's dt takes.
        lost_type: the simulator's CONTACT_LOST header type; such headers are skipped. None keeps every header.
    """

    def __init__(self, knife_colliders, dt, lost_type=None):
        self.knife = {int(k): str(v) for k, v in knife_colliders.items()}
        self.dt = float(dt)
        self.lost_type = lost_type
        self.by_step = {}  # physics step -> [{"knife", "other_actor", "normal", "impulse", "position"}]
        self.errors = {}  # record_errors' form: name -> {first_error, count}
        self.closed = False  # set when the episode ends: the subscription may still call, and its contacts are then ignored

    def note_error(self, name, err):
        """Name a failure in record_errors' form: the first error's line and the count."""
        text = (str(err).splitlines() or [""])[0]
        entry = self.errors.setdefault(name, {"first_error": f"{type(err).__name__}: {text}".rstrip(": "), "count": 0})
        entry["count"] += 1

    def on_events(self, headers, data, step):
        """One contact-report callback at physics step `step`. Every contact with a knife collider on one side is kept, with the other side's body
        id (rows() names it). A failure inside is named in errors and does not reach the simulator's callback."""
        if self.closed:
            return
        try:
            for h in headers:
                if self.lost_type is not None and h.type == self.lost_type:
                    continue
                c0, c1 = int(h.collider0), int(h.collider1)
                if c0 in self.knife and c1 not in self.knife:
                    knife, other = c0, int(h.actor1)
                elif c1 in self.knife and c0 not in self.knife:
                    knife, other = c1, int(h.actor0)
                else:
                    continue
                first, count = int(h.contact_data_offset), int(h.num_contact_data)
                for i in range(first, first + count):
                    c = data[i]
                    self.by_step.setdefault(int(step), []).append({
                        "knife": self.knife[knife], "other_actor": other,
                        "normal": [float(v) for v in c.normal], "impulse": [float(v) for v in c.impulse],
                        "position": [float(v) for v in c.position]})
        except Exception as err:  # noqa: BLE001 - the simulator's callback must not fail; the record names the error instead
            self.note_error("knife_contacts_callback", err)

    def other_actor_ids(self):
        """The body path ids the knife's contacts name on their other side (the tofu box, the board, the pieces): the runner decodes each one
        after the run, so a piece cut during the episode is covered without a list of names made at its start."""
        return {int(it["other_actor"]) for items in self.by_step.values() for it in items}

    def rows(self, resolve):
        """The contacts per physics step, as the knife records read them: body0 is the knife collider's path, body1 the other side's body path.
        resolve maps a body id to its path; an id it does not know stays the id's text, which names no tofu and so is no touch. Steps without a
        contact are absent from the result."""
        out = {}
        for step, items in self.by_step.items():
            out[step] = [{"body0": it["knife"], "body1": resolve.get(it["other_actor"]) or str(it["other_actor"]), "dt": self.dt,
                          "normal": it["normal"], "impulse": it["impulse"], "position": it["position"]} for it in items]
        return out
