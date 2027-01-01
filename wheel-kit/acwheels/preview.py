"""Offscreen pictures of a model with reflections, to judge a wheel by. Close to the game's shader, not the same."""
import io

import moderngl
import numpy as np
from acrhd.render import look_at, perspective
from PIL import Image

VS = '''#version 330
uniform mat4 mvp; in vec3 p; in vec3 n; in vec2 uv; out vec3 vn; out vec2 vuv; out vec3 vp;
void main(){ gl_Position=mvp*vec4(p,1); vn=n; vuv=uv; vp=p; }'''
FS = '''#version 330
uniform sampler2D tex; uniform vec3 eye; uniform vec4 light; uniform vec4 fres; uniform bool blend, atest;
in vec3 vn; in vec2 vuv; in vec3 vp; out vec4 c;
vec3 sky(vec3 d){
  float up=d.y; vec3 s=mix(vec3(.92,.95,1.0),vec3(.35,.50,.78),smoothstep(0.0,.75,up));
  s=mix(s,vec3(1.5),smoothstep(.55,.62,up)*(1.0-smoothstep(.80,.86,up))*step(0.15,abs(d.x)));
  vec3 g=mix(vec3(.50,.49,.47),vec3(.24,.24,.24),smoothstep(0.0,-.6,up));
  return mix(g,s,smoothstep(-.04,.03,up)); }
void main(){
  vec4 t=texture(tex,vuv); if(atest&&t.a<.4) discard;
  vec3 N=normalize(vn),V=normalize(eye-vp); if(!gl_FrontFacing) N=-N;
  vec3 L=normalize(vec3(sign(eye.x)*.55,.75,.35)),R=reflect(-V,N);
  vec3 a=t.rgb*(light.x*(1.0+.55*N.y)*1.5+light.y*max(dot(N,L),0.)*2.6);
  a+=light.z*pow(max(dot(R,L),0.),max(light.w,1.))*.8*(.3+.7*t.rgb);
  float f=min(fres.z,fres.x+pow(1.-max(dot(N,V),0.),max(fres.y,.5))*step(.0001,fres.z));
  vec3 o=mix(a,sky(R)*(blend?vec3(1):mix(vec3(1),t.rgb/max(max(t.r,t.g),max(t.b,.01)),.35))*mix(.25,1.,smoothstep(.05,.6,max(t.r,t.g))),f);
  o=o*1.15/(1.0+o*.35); c=vec4(pow(o,vec3(.85)),blend?t.a:1.); }'''


class Studio:
    def __init__(self, size=(1100, 900)):
        self.ctx, self.size, self.tex = moderngl.create_standalone_context(), size, {}
        self.prog = self.ctx.program(vertex_shader=VS, fragment_shader=FS)
        self.ms = self.ctx.framebuffer([self.ctx.renderbuffer(size, 4, samples=8)], self.ctx.depth_renderbuffer(size, samples=8))
        self.fbo = self.ctx.framebuffer([self.ctx.renderbuffer(size, 4)])

    def _texture(self, name, data):
        if name not in self.tex:
            try:
                im = Image.open(io.BytesIO(data)).convert('RGBA')
            except Exception:                                   # a format Pillow cannot read
                im = Image.new('RGBA', (4, 4), (150, 150, 150, 255))
            t = self.tex[name] = self.ctx.texture(im.size, 4, im.tobytes())
            t.build_mipmaps()
            t.anisotropy = 8.0
        return self.tex[name]

    def shoot(self, items, eye, target, out=None, fov=30, clear=(.80, .82, .84)):
        """items: (pos, normal, uv, tri, texture name, texture bytes, material values, blend 0/1, alpha test)."""
        ctx, a = self.ctx, self.size[0] / self.size[1]
        self.ms.use()
        ctx.clear(*clear, 1)
        ctx.enable(moderngl.DEPTH_TEST | moderngl.BLEND)
        ctx.disable(moderngl.CULL_FACE)
        self.prog['mvp'].write((perspective(fov, a) @ look_at(eye, target)).T.astype('f4').tobytes())
        self.prog['eye'].value = tuple(map(float, eye))
        for pos, nrm, uv, tri, name, data, v, blend, atest in sorted(items, key=lambda i: bool(i[7])):
            g = lambda k, d=0.0: float(v.get(k, d))
            self._texture(name, data).use()
            self.prog['light'].value = (g('ksAmbient'), g('ksDiffuse'), min(g('ksSpecular'), 1.0), g('ksSpecularEXP', 1))
            self.prog['fres'].value = (min(g('fresnelC'), 1.0), g('fresnelEXP', 5), g('fresnelMaxLevel'), 0)
            self.prog['blend'].value, self.prog['atest'].value = bool(blend), bool(atest)
            self.ms.depth_mask = not blend
            vbo = ctx.buffer(np.c_[pos, nrm, uv].astype('f4').tobytes())
            vao = ctx.vertex_array(self.prog, [(vbo, '3f 3f 2f', 'p', 'n', 'uv')], ctx.buffer(np.asarray(tri, 'u4').tobytes()))
            vao.render()
            vao.release()
            vbo.release()
        self.ms.depth_mask = True
        ctx.copy_framebuffer(self.fbo, self.ms)
        im = Image.frombytes('RGB', self.size, self.fbo.read(components=3)).transpose(Image.FLIP_TOP_BOTTOM)
        if out:
            im.save(out)
        return im


def model_items(m, keep=lambda names: True):
    """What to draw of a whole model (acaero.model.Model)."""
    data, out = {t.name.lower(): t.data for t in m.textures}, []
    for n, w, path in m.root.walk():
        if n.cls != 2 or not n.renderable or not keep([a.name for a in path] + [n.name]):
            continue
        mat = m.materials[n.material]
        name = next((t for s, _, t in mat.slots if s == 'txDiffuse'), '')
        nrm = n.verts['nrm'] @ w[:3, :3]
        nrm = nrm / np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-9)
        out.append((n.verts['pos'] @ w[:3, :3] + w[3, :3], nrm, n.verts['uv'], n.idx.reshape(-1, 3), name, data.get(name.lower(), b''),
                    {p.name: p.value for p in mat.props}, bool(mat.blend) or bool(n.flags[2]), mat.alpha_tested))
    return out


def surface_items(parts):
    from . import finish
    out = []
    for part in parts.values():
        for s in part:
            x = lambda q: np.c_[q[:, 2], q[:, 1], -q[:, 0]]
            out.append((x(s.pos), x(s.normal), s.uv, s.tri, s.kind, finish.texture(s.kind).data, finish.FINISH[s.kind][2], 0, 0))
    return out
