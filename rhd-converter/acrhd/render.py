"""Small offscreen OpenGL preview renderer for KN5 node trees (verification only, not AC's shading)."""
import io

import moderngl
import numpy as np
from PIL import Image, ImageDraw

VS = '''#version 330
uniform mat4 mvp; in vec3 p; in vec3 n; in vec2 uv; out vec3 vn; out vec2 vuv; out vec3 vp;
void main(){ gl_Position = mvp*vec4(p,1); vn=n; vuv=uv; vp=p; }'''
FS = '''#version 330
uniform sampler2D tex; uniform vec3 eye; uniform bool blend, atest; in vec3 vn; in vec2 vuv; in vec3 vp; out vec4 c;
void main(){ vec4 t=texture(tex,vuv); if(atest && t.a<0.4) discard; vec3 N=normalize(vn), V=normalize(eye-vp);
 float l=0.45+0.55*max(dot(N,V),0.0)+0.35*max(N.y,0.0);
 vec3 a=t.rgb*l; a=(a*1.8)/(1.0+a*0.9); c=vec4(pow(a,vec3(0.75)), blend? t.a : 1.0); }'''


def look_at(eye, target, up=(0, 1, 0)):
    eye, target = np.array(eye, 'f8'), np.array(target, 'f8')
    f = target - eye
    f /= np.linalg.norm(f)
    r = np.cross(f, up)
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    m = np.eye(4)
    m[0, :3], m[1, :3], m[2, :3] = r, u, -f
    m[:3, 3] = -m[:3, :3] @ eye
    return m


def perspective(fov, aspect, near=0.02, far=30):
    t = 1 / np.tan(np.radians(fov) / 2)
    return np.array([[t / aspect, 0, 0, 0], [0, t, 0, 0],
                     [0, 0, (far + near) / (near - far), 2 * far * near / (near - far)], [0, 0, -1, 0]])


def ortho(half_h, aspect, near=0.0, far=10):
    return np.array([[1 / (half_h * aspect), 0, 0, 0], [0, 1 / half_h, 0, 0],
                     [0, 0, -2 / (far - near), -(far + near) / (far - near)], [0, 0, 0, 1]])


class Renderer:
    def __init__(self, kn5, size=(1600, 1000)):
        self.ctx = moderngl.create_standalone_context()
        self.kn5, self.size, self.tex, self.failed = kn5, size, {}, set()
        self.prog = self.ctx.program(vertex_shader=VS, fragment_shader=FS)
        self.ms = self.ctx.framebuffer([self.ctx.renderbuffer(size, 4, samples=4)],
                                       self.ctx.depth_renderbuffer(size, samples=4))
        self.fbo = self.ctx.framebuffer([self.ctx.renderbuffer(size, 4)])

    def texture(self, kn5, name):
        key = (id(kn5), name)
        if key not in self.tex:
            try:
                im = Image.open(io.BytesIO(kn5.textures[name])).convert('RGBA')
            except Exception:
                self.failed.add(name)
                im = Image.new('RGBA', (4, 4), (150, 150, 150, 255))
            t = self.ctx.texture(im.size, 4, im.tobytes())
            t.build_mipmaps()
            t.anisotropy = 8.0
            self.tex[key] = t
        return self.tex[key]

    def render(self, meshes, eye, target, out, fov=60, up=(0, 1, 0), half_h=None, label=None, cull=True, extra=None):
        """meshes: iterable of (node, world). half_h switches to an orthographic view.
        extra: (other kn5, its meshes) to draw as well, e.g. the driver."""
        a = self.size[0] / self.size[1]
        proj = ortho(half_h, a) if half_h else perspective(fov, a)
        mvp = proj @ look_at(eye, target, up)
        ctx = self.ctx
        self.ms.use()
        ctx.clear(0.45, 0.55, 0.65, 1)
        ctx.enable(moderngl.DEPTH_TEST | moderngl.BLEND)
        (ctx.enable if cull else ctx.disable)(moderngl.CULL_FACE)
        self.prog['mvp'].write(mvp.T.astype('f4').tobytes())
        self.prog['eye'].value = tuple(map(float, eye))
        todo = [(n, w, self.kn5) for n, w in meshes] + [(n, w, extra[0]) for n, w in (extra[1] if extra else ())]
        todo.sort(key=lambda t: bool(t[2].materials[t[0].material][3] or t[0].flags[2]))
        for n, w, kn5 in todo:
            _, shader, slots, blend = kn5.materials[n.material]
            blend = bool(blend) or bool(n.flags[2])
            self.texture(kn5, slots.get('txDiffuse', '')).use()
            self.prog['blend'].value = blend
            self.prog['atest'].value = shader.startswith('ksPerPixelAT')
            self.ms.depth_mask = not blend
            v = np.empty((len(n.verts), 8), 'f4')
            v[:, :3] = n.verts['pos'] @ w[:3, :3] + w[3, :3]
            v[:, 3:6] = n.verts['nrm'] @ w[:3, :3]
            v[:, 6:] = n.verts['uv']
            vbo, ibo = ctx.buffer(v.tobytes()), ctx.buffer(n.idx.astype('u4').tobytes())
            vao = ctx.vertex_array(self.prog, [(vbo, '3f 3f 2f', 'p', 'n', 'uv')], ibo)
            vao.render()
            for o in (vao, vbo, ibo):
                o.release()
        self.ms.depth_mask = True
        ctx.copy_framebuffer(self.fbo, self.ms)
        im = Image.frombytes('RGB', self.size, self.fbo.read(components=3)).transpose(Image.FLIP_TOP_BOTTOM)
        if label:
            ImageDraw.Draw(im).text((12, 10), label, fill=(255, 255, 0), font_size=28)
        im.save(out)
