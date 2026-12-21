"""[ours] wp.launch 를 바꿔치기해 커널마다 미리 만든 Launch 객체(record_cmd)를 다시 쓴다 — 바뀐 인자만 다시 넣음.

innerinner 솔버(simfoundry/cutting/mpm.py)는 부분 단계마다 커널 ~17개를 띄우고, super(RTX 3060)에서 1번에 ~93 µs 가
Python 인자 꾸리기에 든다(프레임 1/60 s 당 2,959번 → 실시간의 4%, synth/innercut_live.py 측정). 솔버 코드는 그대로 둔다.
배열은 같은 객체면 건너뛰고(포인터가 같음), 구조체는 내용이 바뀔 수 있어 매번 다시 넣는다. 결과는 원래 launch 와 같다.
"""
import warp as wp

_orig = wp.launch
_cache = {}
_SCALAR = (int, float, bool)


def _key(kernel, dim, device, block_dim, max_blocks, n):
    d = dim if isinstance(dim, int) else tuple(dim)
    return (id(kernel), d, str(device), block_dim, max_blocks, n)


def fast_launch(kernel, dim, inputs=(), outputs=(), adj_inputs=(), adj_outputs=(), device=None, stream=None,
                adjoint=False, record_tape=True, record_cmd=False, max_blocks=0, block_dim=256, **kw):
    if adjoint or record_cmd or adj_inputs or adj_outputs or kw or stream is not None:
        return _orig(kernel, dim, inputs=inputs, outputs=outputs, adj_inputs=adj_inputs, adj_outputs=adj_outputs,
                     device=device, stream=stream, adjoint=adjoint, record_tape=record_tape, record_cmd=record_cmd,
                     max_blocks=max_blocks, block_dim=block_dim, **kw)
    args = list(inputs) + list(outputs)
    k = _key(kernel, dim, device, block_dim, max_blocks, len(args))
    ent = _cache.get(k)
    if ent is None:
        cmd = _orig(kernel, dim, inputs=inputs, outputs=outputs, device=device, record_cmd=True,
                    max_blocks=max_blocks, block_dim=block_dim)
        ent = _cache[k] = [cmd, list(args)]
    else:
        cmd, old = ent
        for i, v in enumerate(args):
            o = old[i]
            if v is o and not hasattr(v, "_cls"):          # 같은 배열(또는 같은 불변 값)
                continue
            if type(v) in _SCALAR and type(o) is type(v) and v == o:
                continue
            cmd.set_param_at_index(i, v)
            old[i] = v
    ent[0].launch()


def install():
    wp.launch = fast_launch
    import sys
    for name, mod in list(sys.modules.items()):      # `from warp import launch` 로 가져간 곳까지
        if mod is not None and getattr(mod, "launch", None) is _orig and name != "warp":
            setattr(mod, "launch", fast_launch)
