"""Partition prioritized two-packet leases without changing their IDs or replay order."""

def partition(leases, shards):
    if type(shards) is not int or not 1 <= shards <= 18:
        raise ValueError("unsupported actor count")
    if len(leases) != 80 or any(len(row)!=3 for row in leases):
        raise ValueError("expected the canonical 80 two-packet leases")
    packet_ids = [packet for row in leases for packet in row[1:]]
    if len(set(packet_ids)) != 160:
        raise ValueError("duplicate lease or packet")
    return tuple(tuple(tuple(row) for row in leases[i::shards]) for i in range(shards))

def pick_width(total_limit, active_jobs, support_jobs, requested):
    if any(type(x) is not int or x < 0 for x in (total_limit, active_jobs, support_jobs, requested)):
        raise ValueError("invalid runner budget")
    return max(0,min(18, requested,total_limit-active_jobs-support_jobs))

def wave_layout(plan, width):
    """Preserve the old 8-runner layout, extending it to uneven shard sizes."""
    import re
    leases = plan["prioritizedLeases"]
    early_order = plan["optimizer_order"]
    if len(early_order)!=1280 or len(set(early_order))!=1280:
        raise ValueError("non-canonical optimizer order")
    owners = partition(leases, width)
    packets = {q["task"]: {m["name"].removesuffix(".json.gz") for m in q["rows"]}
               for q in plan["packets"]}
    if len(plan["packets"])!=160 or len(packets)!=160 or any(len(x)!=8 for x in packets.values()):
        raise ValueError("non-canonical packet identities")
    todo = [n for _,a,b in leases for n in (a,b)]
    if set(todo)!=set(packets) or len(set.union(*packets.values())) != 1280 or set.union(*packets.values()) != set(early_order):
        raise ValueError("packet and optimizer identity mismatch")
    if not all(re.fullmatch(r"[A-Za-z0-9_-]{1,60}",k) for k in packets):
        raise ValueError("unsafe packet name")
    first32 = set(early_order[:32])
    hot = sum(bool(first32 & (packets[a] | packets[b])) for _,a,b in leases)
    first = (hot+width-1)//width
    output = {}
    for i, group in enumerate(owners):
        k=len(group)
        front=max(1,min(first,k-2))
        mid=(front+k)//2
        for w, (lo, hi) in enumerate(((0,front),(front,mid),(mid,k))):
            output[f"s{i}-w{w}.tar"]=[n for _,a,b in group[lo:hi] for n in (a,b)]
    covered={key for name, keys in output.items() if name.endswith("-w0.tar") for key in keys}
    if any(not n in covered for n, rows in packets.items() if first32 & rows):
        raise ValueError("first optimizer input not in wave zero")
    return output
