#include <glad/glad.h>
#include <GLFW/glfw3.h>
#include <iostream>
#include <vector>
#include <functional>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

static const double PI  = 3.14159265358979323846;
static const double DEG = PI / 180.0;

// масштабы
static const double AU      = 40.0;   // 1 а.е. в единицах сцены
static const double SUN_R   = 4.0;    // радиус Солнца
static const double EARTH_R = 1.0;
static const double MOON_R  = 0.3;
static const double MOON_A  = 2.7;    // большая полуось орбиты Луны

// векторы
struct Vec3 { double x, y, z; };
static Vec3 add(Vec3 a, Vec3 b)   { return Vec3{a.x + b.x, a.y + b.y, a.z + b.z}; }
static Vec3 sub(Vec3 a, Vec3 b)   { return Vec3{a.x - b.x, a.y - b.y, a.z - b.z}; }
static Vec3 mul(Vec3 a, double s) { return Vec3{a.x * s, a.y * s, a.z * s}; }
static double dot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static Vec3 cross(Vec3 a, Vec3 b) {
    return Vec3{a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
static double len(Vec3 a) { return std::sqrt(dot(a, a)); }
static Vec3 norm(Vec3 a) { double l = len(a); return l > 0 ? mul(a, 1.0 / l) : a; }

// данные планет
struct Planet {
    const char* name;
    double a;        // большая полуось, а.е.
    double e;        // эксцентриситет
    double period;   // период обращения, сутки
    double incl;     // наклонение орбиты, град
    double node;     // долгота восходящего узла, град
    double peri;     // долгота перигелия, град
    double M0;       // начальная средняя аномалия, град
    double radius;   // условный радиус
    double spin;     // период вращения, сутки (<0 - обратное)
    double tilt;     // наклон оси, град
};

static Planet PL[8] = {
    {"Mercury", 0.387, 0.2056,    87.97, 7.00,  48.3,  77.5,  10, 0.38,   58.65,   0.03},
    {"Venus",   0.723, 0.0068,   224.70, 3.39,  76.7, 131.5,  80, 0.95, -243.02, 177.40},
    {"Earth",   1.000, 0.0167,   365.26, 0.00,   0.0, 102.9, 100, EARTH_R, 0.99727, 23.44},
    {"Mars",    1.524, 0.0934,   686.98, 1.85,  49.6, 336.0, 200, 0.53,    1.026,  25.19},
    {"Jupiter", 5.203, 0.0489,  4332.59, 1.30, 100.5,  14.3, 300, 2.80,    0.4135,  3.13},
    {"Saturn",  9.537, 0.0565, 10759.22, 2.49, 113.7,  92.4, 150, 2.50,    0.444,  26.73},
    {"Uranus", 19.191, 0.0457, 30688.5,  0.77,  74.0, 170.9,  60, 1.70,   -0.718,  97.77},
    {"Neptune",30.07,  0.0113, 60182.0,  1.77, 131.8,  44.97, 20, 1.70,    0.671,  28.32}
};

// Луна (относительно Земли)
static const double MOON_E = 0.0549, MOON_PERIOD = 27.32, MOON_INCL = 5.14,
                    MOON_NODE = 60.0, MOON_PERI = 150.0, MOON_M0 = 0.0;

// Индексы тел: 0 Солнце, 1..8 планеты, 9 Луна
static double bodyRadius(int i) {
    if (i == 0) return SUN_R;
    if (i == 9) return MOON_R;
    return PL[i - 1].radius;
}

// орбитальная механика
// Положение на эллипсе (Солнце / планета в фокусе), уравнение Кеплера M = E - e sin E
static Vec3 orbitPos(double a, double e, double incl, double node, double peri, double Mrad) {
    double M = std::fmod(Mrad, 2.0 * PI);
    double E = M;
    for (int i = 0; i < 8; i++) E -= (E - e * std::sin(E) - M) / (1.0 - e * std::cos(E));
    double x = a * (std::cos(E) - e);
    double y = a * std::sqrt(1.0 - e * e) * std::sin(E);
    double inc = incl * DEG, om = (peri - node) * DEG, Om = node * DEG;
    double qx = x * std::cos(om) - y * std::sin(om);
    double qy = x * std::sin(om) + y * std::cos(om);
    double X = qx, Y = qy * std::sin(inc), Z = -qy * std::cos(inc);
    return Vec3{X * std::cos(Om) + Z * std::sin(Om), Y, -X * std::sin(Om) + Z * std::cos(Om)};
}

static Vec3 planetPos(int i, double t) {
    const Planet& p = PL[i];
    double M = (p.M0 + 360.0 * t / p.period) * DEG;
    return orbitPos(p.a * AU, p.e, p.incl, p.node, p.peri, M);
}

static Vec3 moonRel(double t) {
    double M = (MOON_M0 + 360.0 * t / MOON_PERIOD) * DEG;
    return orbitPos(MOON_A, MOON_E, MOON_INCL, MOON_NODE, MOON_PERI, M);
}

static void computeAll(double t, Vec3* P) {
    P[0] = Vec3{0, 0, 0};
    for (int i = 0; i < 8; i++) P[i + 1] = planetPos(i, t);
    P[9] = add(P[3], moonRel(t));
}

// процедурные текстуры
static float clampf(float x, float a, float b) { return x < a ? a : (x > b ? b : x); }
static float mixf(float a, float b, float t) { return a + (b - a) * t; }
static float smooth(float e0, float e1, float x) {
    float t = clampf((x - e0) / (e1 - e0), 0.f, 1.f);
    return t * t * (3.f - 2.f * t);
}

static float hash2(int x, int y, int seed) {
    unsigned int n = (unsigned)x * 374761393u + (unsigned)y * 668265263u + (unsigned)seed * 2246822519u;
    n = (n ^ (n >> 13)) * 1274126177u;
    n ^= (n >> 16);
    return (n & 0xFFFFFFu) / 16777215.0f;
}

// value-noise, периодический по x (шов текстуры не виден)
static float vnoise(float x, float y, int perX, int seed) {
    int xi = (int)std::floor(x), yi = (int)std::floor(y);
    float fx = x - xi, fy = y - yi;
    fx = fx * fx * (3.f - 2.f * fx);
    fy = fy * fy * (3.f - 2.f * fy);
    int x0 = ((xi % perX) + perX) % perX, x1 = (x0 + 1) % perX;
    float a = hash2(x0, yi, seed),     b = hash2(x1, yi, seed);
    float c = hash2(x0, yi + 1, seed), d = hash2(x1, yi + 1, seed);
    return mixf(mixf(a, b, fx), mixf(c, d, fx), fy);
}

static float fbm(float u, float v, int oct, int seed) {
    float sum = 0, amp = 1, nrm = 0;
    int fx = 4, fy = 2;
    for (int o = 0; o < oct; o++) {
        sum += amp * vnoise(u * fx, v * fy, fx, seed + o * 13);
        nrm += amp;
        amp *= 0.5f;
        fx *= 2; fy *= 2;
    }
    return sum / nrm;
}

typedef std::function<void(float, float, unsigned char*)> PixelFn;

static void setRGBA(unsigned char* p, float r, float g, float b, float a = 1.f) {
    p[0] = (unsigned char)(clampf(r, 0, 1) * 255);
    p[1] = (unsigned char)(clampf(g, 0, 1) * 255);
    p[2] = (unsigned char)(clampf(b, 0, 1) * 255);
    p[3] = (unsigned char)(clampf(a, 0, 1) * 255);
}

static GLuint makeTexture(int w, int h, PixelFn fn) {
    std::vector<unsigned char> img((size_t)w * h * 4);
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++)
            fn((x + 0.5f) / w, (y + 0.5f) / h, &img[((size_t)y * w + x) * 4]);
    GLuint id;
    glGenTextures(1, &id);
    glBindTexture(GL_TEXTURE_2D, id);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_GENERATE_MIPMAP, GL_TRUE);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, img.data());
    return id;
}

enum { T_SUN, T_MERCURY, T_VENUS, T_EARTH_DAY, T_EARTH_NIGHT, T_MOON, T_MARS,
       T_JUPITER, T_SATURN, T_URANUS, T_NEPTUNE, T_RING, T_SHADOW, T_COUNT };
static GLuint tex[T_COUNT];

// Грубая карта материков: эллипсы {долгота, широта, полуось по долготе, полуось по широте}
// Берег делается неровным за счёт шума. Значение > 0.5 - суша.
static float landH(float u, float v) {
    static const float B[][4] = {
        {-100, 45, 30, 20}, {-100, 28, 15, 10}, {-85, 15, 8, 8},    // Сев. Америка
        {-60, -15, 15, 25},                                         // Юж. Америка
        {-40, 72, 14, 9},                                           // Гренландия
        {15, 50, 22, 12},                                           // Европа
        {20, 5, 22, 32},                                            // Африка
        {85, 50, 55, 22}, {78, 22, 10, 12}, {105, 12, 9, 12},       // Азия, Индия, Индокитай
        {134, -25, 18, 11}                                          // Австралия
    };
    float lon = 180.f - 360.f * u, lat = 90.f - 180.f * v;
    float m = -3.f;
    for (int i = 0; i < 11; i++) {
        float dx = std::fmod(lon - B[i][0] + 540.f, 360.f) - 180.f;
        float dy = lat - B[i][1];
        float d = (dx / B[i][2]) * (dx / B[i][2]) + (dy / B[i][3]) * (dy / B[i][3]);
        if (1.f - d > m) m = 1.f - d;
    }
    return 0.5f + 0.25f * m + 0.25f * (fbm(u, v, 6, 7) - 0.5f);
}

static void createTextures() {
    tex[T_SUN] = makeTexture(512, 256, [](float u, float v, unsigned char* p) {
        float f = fbm(u, v, 6, 101);
        setRGBA(p, 1.0f, 0.55f + 0.4f * f, 0.10f + 0.30f * f * f);
    });
    tex[T_MERCURY] = makeTexture(512, 256, [](float u, float v, unsigned char* p) {
        float g = 0.25f + 0.5f * fbm(u, v, 7, 5);
        g *= 0.8f + 0.4f * vnoise(u * 64, v * 32, 64, 9);
        setRGBA(p, g, g * 0.97f, g * 0.92f);
    });
    tex[T_VENUS] = makeTexture(512, 256, [](float u, float v, unsigned char* p) {
        float f = fbm(u, v, 5, 21);
        float s = 0.75f + 0.5f * f;
        setRGBA(p, 0.93f * s, 0.80f * s, 0.50f * s);
    });
    tex[T_MOON] = makeTexture(512, 256, [](float u, float v, unsigned char* p) {
        float base = 0.45f + 0.45f * fbm(u, v, 7, 8);
        float mare = smooth(0.50f, 0.58f, fbm(u, v, 3, 4));
        float g = base * (1.f - 0.45f * mare);
        g *= 0.85f + 0.30f * vnoise(u * 128, v * 64, 128, 3);
        setRGBA(p, g, g, g * 0.97f);
    });
    tex[T_MARS] = makeTexture(512, 256, [](float u, float v, unsigned char* p) {
        float f = fbm(u, v, 6, 31);
        float dark = smooth(0.45f, 0.60f, fbm(u, v, 3, 32));
        float r = mixf(0.72f * (0.7f + 0.5f * f), 0.35f, dark * 0.6f);
        float g = mixf(0.33f * (0.7f + 0.5f * f), 0.20f, dark * 0.6f);
        float b = mixf(0.16f * (0.7f + 0.5f * f), 0.15f, dark * 0.6f);
        float lat = std::fabs(v - 0.5f) * 2.f;
        float cap = smooth(0.90f, 0.94f, lat);
        setRGBA(p, mixf(r, 0.95f, cap), mixf(g, 0.95f, cap), mixf(b, 0.97f, cap));
    });
    tex[T_JUPITER] = makeTexture(512, 256, [](float u, float v, unsigned char* p) {
        float n = fbm(u, v, 5, 41);
        float t = 0.5f + 0.5f * std::sin(v * (float)PI * 14.f + (n - 0.5f) * 5.f);
        float r = mixf(0.62f, 0.90f, t), g = mixf(0.42f, 0.80f, t), b = mixf(0.28f, 0.65f, t);
        float du = (u - 0.3f) / 0.06f, dv = (v - 0.62f) / 0.035f;
        float d = du * du + dv * dv;
        if (d < 1.f) { float k = 1.f - d; r = mixf(r, 0.75f, k); g = mixf(g, 0.30f, k); b = mixf(b, 0.20f, k); }
        setRGBA(p, r, g, b);
    });
    tex[T_SATURN] = makeTexture(512, 256, [](float u, float v, unsigned char* p) {
        float n = fbm(u, v, 5, 51);
        float t = 0.5f + 0.5f * std::sin(v * (float)PI * 18.f + (n - 0.5f) * 3.f);
        t *= 0.6f;
        setRGBA(p, mixf(0.75f, 0.92f, t), mixf(0.65f, 0.84f, t), mixf(0.45f, 0.62f, t));
    });
    tex[T_URANUS] = makeTexture(512, 256, [](float u, float v, unsigned char* p) {
        float n = fbm(u, v, 4, 61);
        float s = 0.93f + 0.10f * std::sin(v * (float)PI * 8.f + n);
        setRGBA(p, 0.55f * s, 0.82f * s, 0.88f * s);
    });
    tex[T_NEPTUNE] = makeTexture(512, 256, [](float u, float v, unsigned char* p) {
        float n = fbm(u, v, 5, 71);
        float s = 0.85f + 0.30f * n;
        float streak = smooth(0.62f, 0.72f, fbm(u * 2.f, v * 6.f, 4, 72)) * 0.5f;
        setRGBA(p, 0.20f * s + streak, 0.35f * s + streak, 0.85f * s + streak * 0.6f);
    });

    // Земля, день
    tex[T_EARTH_DAY] = makeTexture(1024, 512, [](float u, float v, unsigned char* p) {
        float h = landH(u, v);
        float lat = std::fabs(v - 0.5f) * 2.f;
        float n = fbm(u, v, 3, 31);
        if (lat > 0.86f + 0.05f * (n - 0.5f)) { setRGBA(p, 0.95f, 0.97f, 1.0f); return; }
        if (h < 0.5f) {
            float k = clampf((0.5f - h) * 6.f, 0.f, 1.f);
            setRGBA(p, mixf(0.05f, 0.02f, k), mixf(0.30f, 0.09f, k), mixf(0.50f, 0.30f, k));
        } else {
            float m = fbm(u, v, 5, 19);
            float r = 0.12f, g = 0.38f, b = 0.10f;
            if (lat < 0.55f && m < 0.45f) { r = 0.65f; g = 0.55f; b = 0.32f; }
            if (h > 0.66f) { r = 0.45f; g = 0.40f; b = 0.35f; }
            float s = 0.8f + 0.4f * n;
            setRGBA(p, r * s, g * s, b * s);
        }
    });
    // Земля, ночь (огни городов)
    tex[T_EARTH_NIGHT] = makeTexture(1024, 512, [](float u, float v, unsigned char* p) {
        float h = landH(u, v);
        float lat = std::fabs(v - 0.5f) * 2.f;
        float c = 0.f;
        if (h > 0.5f && lat < 0.8f) {
            float cluster = smooth(0.50f, 0.62f, fbm(u, v, 4, 77));
            float dots = smooth(0.62f, 0.85f, vnoise(u * 256.f, v * 128.f, 256, 3));
            c = cluster * dots;
        }
        setRGBA(p, c, c * 0.82f, c * 0.45f);
    });

    // Кольца Сатурна: радиус диска rho = sin(pi*v), 1.0 = внешний край
    tex[T_RING] = makeTexture(8, 1024, [](float u, float v, unsigned char* p) {
        float rho = std::sin((float)PI * v);
        float a = 0.f;
        if (rho < 0.62f) a = 0.15f;
        else if (rho < 0.80f) a = 0.90f;
        else if (rho < 0.83f) a = 0.05f;
        else if (rho < 0.97f) a = (rho > 0.93f && rho < 0.935f) ? 0.10f : 0.70f;
        float rip = 0.5f + 0.5f * std::sin(rho * 300.f + 5.f * std::sin(rho * 40.f));
        a *= 0.8f + 0.2f * rip;
        a *= smooth(0.55f, 0.57f, rho) * (1.f - smooth(0.96f, 0.98f, rho));
        float s = 0.85f + 0.15f * rip;
        setRGBA(p, 0.85f * s, 0.77f * s, 0.62f * s, a);
    });

    // Текстура тени: обновляется каждый кадр при затмении
    glGenTextures(1, &tex[T_SHADOW]);
    glBindTexture(GL_TEXTURE_2D, tex[T_SHADOW]);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
}

// единственный объект: сфера
static GLuint sphereList = 0;

static void sphereVertex(float theta, float phi, float u, float v) {
    float x = std::sin(theta) * std::cos(phi);
    float y = std::cos(theta);
    float z = std::sin(theta) * std::sin(phi);
    glNormal3f(x, y, z);
    glTexCoord2f(u, v);
    glVertex3f(x, y, z);
}

static void buildSphere() {
    const int ST = 200, SL = 256;     // чётные, чтобы экватор лежал на стыке стеков
    sphereList = glGenLists(1);
    glNewList(sphereList, GL_COMPILE);
    glBegin(GL_QUADS);
    for (int i = 0; i < ST; i++) {
        float t0 = (float)(PI * i / ST), t1 = (float)(PI * (i + 1) / ST);
        float v0 = (float)i / ST, v1 = (float)(i + 1) / ST;
        for (int j = 0; j < SL; j++) {
            float p0 = (float)(2 * PI * j / SL), p1 = (float)(2 * PI * (j + 1) / SL);
            float u0 = (float)j / SL, u1 = (float)(j + 1) / SL;
            // обход против часовой стрелки снаружи
            sphereVertex(t0, p0, u0, v0);
            sphereVertex(t0, p1, u1, v0);
            sphereVertex(t1, p1, u1, v1);
            sphereVertex(t1, p0, u0, v1);
        }
    }
    glEnd();
    glEndList();
}

static void drawBody(const Vec3& p, float tilt, float spin, float sx, float sy, float sz) {
    glPushMatrix();
    glTranslated(p.x, p.y, p.z);
    glRotatef(tilt, 0, 0, 1);
    glRotatef(spin, 0, 1, 0);
    glScalef(sx, sy, sz);
    glCallList(sphereList);
    glPopMatrix();
}

static void drawBody(const Vec3& p, float tilt, float spin, float r) {
    drawBody(p, tilt, spin, r, r, r);
}

// затмения (тени)
// Площадь пересечения двух кругов радиусов R и r на расстоянии d между центрами
static double lensArea(double R, double r, double d) {
    if (d >= R + r) return 0.0;
    if (d <= std::fabs(R - r)) { double m = R < r ? R : r; return PI * m * m; }
    double a = (d * d + r * r - R * R) / (2 * d * r);
    double b = (d * d + R * R - r * r) / (2 * d * R);
    a = a < -1 ? -1 : (a > 1 ? 1 : a);
    b = b < -1 ? -1 : (b > 1 ? 1 : b);
    double k = (-d + r + R) * (d + r - R) * (d - r + R) * (d + r + R);
    if (k < 0) k = 0;
    return r * r * std::acos(a) + R * R * std::acos(b) - 0.5 * std::sqrt(k);
}

// Готовит проективную текстуру тени тела occ (радиус ro) на теле rcv (радиус rr).
// Вызывать, когда в GL_MODELVIEW лежит только матрица камеры.
// Радиальный профиль (тень + полутень) считается точно: доля диска Солнца,
// не закрытая occ. Масштаб текстуры вдоль оси тени меняется через q-координату.
static bool setupShadow(const Vec3& occ, double ro, const Vec3& rcv, double rr) {
    const double Rs = SUN_R;
    Vec3 L = norm(occ);            // от Солнца (в начале координат) к occ
    double D = len(occ);
    Vec3 rel = sub(rcv, occ);
    double zc = dot(rel, L);       // расстояние приёмника за occ вдоль луча
    if (zc < 1.2 * rr) return false;
    double lateral = len(sub(rel, mul(L, zc)));
    double k = (Rs + ro) / D;
    double Rpen = ro + zc * k;     // радиус полутени на глубине zc
    if (lateral > Rpen + rr) return false;

    const int N = 128;
    static unsigned char img[N * N * 3];
    double alpha = Rs / (zc + D);  // угловой радиус Солнца
    double beta = ro / zc;         // угловой радиус заслоняющего тела
    for (int j = 0; j < N; j++) {
        for (int i = 0; i < N; i++) {
            double u = ((i + 0.5) / N) * 2.0 - 1.0, v = ((j + 0.5) / N) * 2.0 - 1.0;
            double rn = std::sqrt(u * u + v * v);
            double vis = 1.0;
            if (rn < 1.0) {
                double rho = rn * Rpen;
                double delta = rho * D / (zc * (zc + D));
                vis = 1.0 - lensArea(alpha, beta, delta) / (PI * alpha * alpha);
                if (vis < 0) vis = 0;
            }
            vis = 0.02 + 0.98 * vis;
            unsigned char b = (unsigned char)(vis * 255.0);
            img[(j * N + i) * 3 + 0] = b;
            img[(j * N + i) * 3 + 1] = b;
            img[(j * N + i) * 3 + 2] = b;
        }
    }
    glBindTexture(GL_TEXTURE_2D, tex[T_SHADOW]);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB8, N, N, 0, GL_RGB, GL_UNSIGNED_BYTE, img);

    Vec3 up{0, 1, 0};
    Vec3 e1 = norm(cross(L, up));
    Vec3 e2 = cross(L, e1);
    double lo = dot(L, occ);
    // Q = ro + k * L.(P - O); S = 0.5 * e1.(P - O) + 0.5 * Q; T аналогично
    GLfloat pq[4] = {(GLfloat)(k * L.x), (GLfloat)(k * L.y), (GLfloat)(k * L.z), (GLfloat)(ro - k * lo)};
    GLfloat ps[4] = {(GLfloat)(0.5 * e1.x + 0.5 * k * L.x), (GLfloat)(0.5 * e1.y + 0.5 * k * L.y),
                     (GLfloat)(0.5 * e1.z + 0.5 * k * L.z),
                     (GLfloat)(-0.5 * dot(e1, occ) + 0.5 * (ro - k * lo))};
    GLfloat pt[4] = {(GLfloat)(0.5 * e2.x + 0.5 * k * L.x), (GLfloat)(0.5 * e2.y + 0.5 * k * L.y),
                     (GLfloat)(0.5 * e2.z + 0.5 * k * L.z),
                     (GLfloat)(-0.5 * dot(e2, occ) + 0.5 * (ro - k * lo))};
    GLfloat pr[4] = {0, 0, 0, 0};
    glTexGeni(GL_S, GL_TEXTURE_GEN_MODE, GL_EYE_LINEAR); glTexGenfv(GL_S, GL_EYE_PLANE, ps);
    glTexGeni(GL_T, GL_TEXTURE_GEN_MODE, GL_EYE_LINEAR); glTexGenfv(GL_T, GL_EYE_PLANE, pt);
    glTexGeni(GL_R, GL_TEXTURE_GEN_MODE, GL_EYE_LINEAR); glTexGenfv(GL_R, GL_EYE_PLANE, pr);
    glTexGeni(GL_Q, GL_TEXTURE_GEN_MODE, GL_EYE_LINEAR); glTexGenfv(GL_Q, GL_EYE_PLANE, pq);
    return true;
}

// Проход, умножающий цвет кадра на значение текстуры тени
static void shadowPass(const std::function<void()>& draw) {
    glDisable(GL_LIGHTING);
    glEnable(GL_TEXTURE_2D);
    glBindTexture(GL_TEXTURE_2D, tex[T_SHADOW]);
    glEnable(GL_TEXTURE_GEN_S);
    glEnable(GL_TEXTURE_GEN_T);
    glEnable(GL_TEXTURE_GEN_Q);
    glEnable(GL_BLEND);
    glBlendFunc(GL_ZERO, GL_SRC_COLOR);
    glDepthMask(GL_FALSE);
    glDepthFunc(GL_LEQUAL);
    glEnable(GL_POLYGON_OFFSET_FILL);
    glPolygonOffset(-1.f, -1.f);
    glColor3f(1, 1, 1);
    draw();
    glDisable(GL_POLYGON_OFFSET_FILL);
    glDepthFunc(GL_LESS);
    glDepthMask(GL_TRUE);
    glDisable(GL_BLEND);
    glDisable(GL_TEXTURE_GEN_S);
    glDisable(GL_TEXTURE_GEN_T);
    glDisable(GL_TEXTURE_GEN_Q);
    glEnable(GL_LIGHTING);
}

// Поиск ближайшего затмения (solar - солнечное, иначе лунное)
static bool findEclipse(bool solar, double from, double& out) {
    for (double t = from; t < from + 800.0; t += 0.05) {
        Vec3 E = planetPos(2, t);
        Vec3 m = moonRel(t);
        Vec3 s = norm(mul(E, -1.0));               // Земля -> Солнце
        double along = dot(m, s);
        double l = len(sub(m, mul(s, along)));
        bool hit = solar ? (along > 0 && l < 0.12) : (along < 0 && l < 0.20);
        if (hit) {
            // уточняем: идём, пока расстояние до оси уменьшается
            double best = t, bl = l;
            for (double t2 = t; t2 < t + 3.0; t2 += 0.01) {
                Vec3 E2 = planetPos(2, t2);
                Vec3 m2 = moonRel(t2);
                Vec3 s2 = norm(mul(E2, -1.0));
                double l2 = len(sub(m2, mul(s2, dot(m2, s2))));
                if (l2 < bl) { bl = l2; best = t2; }
            }
            out = best;
            return true;
        }
    }
    return false;
}

// подписи-плашки
// Шрифт 5x7: только буквы, нужные для названий. Каждая строка глифа - 5 бит (1 = закрашено)
struct Glyph { char c; unsigned char row[7]; };
static const Glyph FONT[] = {
    {'A', {0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001}},
    {'C', {0b01110, 0b10001, 0b10000, 0b10000, 0b10000, 0b10001, 0b01110}},
    {'E', {0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111}},
    {'H', {0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001}},
    {'I', {0b01110, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110}},
    {'J', {0b00111, 0b00010, 0b00010, 0b00010, 0b00010, 0b10010, 0b01100}},
    {'M', {0b10001, 0b11011, 0b10101, 0b10101, 0b10001, 0b10001, 0b10001}},
    {'N', {0b10001, 0b11001, 0b10101, 0b10011, 0b10001, 0b10001, 0b10001}},
    {'O', {0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110}},
    {'P', {0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000}},
    {'R', {0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001}},
    {'S', {0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110}},
    {'T', {0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100}},
    {'U', {0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110}},
    {'V', {0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100}},
    {'Y', {0b10001, 0b10001, 0b01010, 0b00100, 0b00100, 0b00100, 0b00100}},
};

// Названия в порядке индексов тел: 0 Солнце, 1..8 планеты, 9 Луна
static const char* NAMES[10] = {"SUN", "MERCURY", "VENUS", "EARTH", "MARS",
                                "JUPITER", "SATURN", "URANUS", "NEPTUNE", "MOON"};

static void quad2d(float x, float y, float w, float h) {
    glVertex2f(x, y); glVertex2f(x + w, y); glVertex2f(x + w, y + h); glVertex2f(x, y + h);
}

// Текст: каждый закрашенный пиксель шрифта рисуется квадратом sc x sc экранных пикселей
static void drawText(const char* s, float x, float y, int sc) {
    glBegin(GL_QUADS);
    for (; *s; s++, x += 6 * sc)
        for (const Glyph& g : FONT)
            if (g.c == *s)
                for (int r = 0; r < 7; r++)
                    for (int c = 0; c < 5; c++)
                        if ((g.row[r] >> (4 - c)) & 1) quad2d(x + c * sc, y + r * sc, (float)sc, (float)sc);
    glEnd();
}

// Для каждого тела: переводим центр в экранные координаты (перспективная проекция вручную)
// и рисуем плашку над телом (у Луны - под ним, чтобы не налезала на Землю).
// f, s, u - оси камеры (вперёд, вправо, вверх), eye - положение камеры
static void drawLabels(const Vec3* P, Vec3 eye, Vec3 f, Vec3 s, Vec3 u, int fw, int fh) {
    double tanH = std::tan(0.5 * 50.0 * DEG);   // половина вертикального угла обзора
    glMatrixMode(GL_PROJECTION); glPushMatrix(); glLoadIdentity();
    glOrtho(0, fw, fh, 0, -1, 1);               // экранные пиксели, начало в левом верхнем углу
    glMatrixMode(GL_MODELVIEW);  glPushMatrix(); glLoadIdentity();
    glDisable(GL_LIGHTING); glDisable(GL_TEXTURE_2D);
    glDisable(GL_DEPTH_TEST); glDisable(GL_CULL_FACE);   // плашки поверх всего
    glEnable(GL_BLEND); glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);

    const int sc = 2;                           // размер пикселя шрифта
    for (int i = 0; i < 10; i++) {
        Vec3 d = sub(P[i], eye);
        double depth = dot(d, f);
        if (depth < 0.1) continue;              // тело за спиной камеры
        double k = (fh / 2.0) / (depth * tanH); // пикселей на единицу сцены
        float cx = (float)(fw / 2.0 + dot(d, s) * k);
        float cy = (float)(fh / 2.0 - dot(d, u) * k);
        float r = (float)(bodyRadius(i) * k);   // радиус тела на экране
        float w = (float)(std::strlen(NAMES[i]) * 6 * sc + 10), h = 7 * sc + 8;
        float x = cx - w / 2;
        float y = (i == 9) ? cy + r + 6 : cy - r - 6 - h;
        x = x < 4 ? 4 : (x > fw - w - 4 ? fw - w - 4 : x);   // плашка не уходит за край окна
        y = y < 4 ? 4 : (y > fh - h - 4 ? fh - h - 4 : y);
        glColor4f(0, 0, 0, 0.6f);
        glBegin(GL_QUADS); quad2d(x, y, w, h); glEnd();
        glColor3f(1, 1, 1);
        drawText(NAMES[i], x + 5, y + 4, sc);
    }

    glDisable(GL_BLEND);
    glEnable(GL_TEXTURE_2D); glEnable(GL_DEPTH_TEST); glEnable(GL_CULL_FACE);
    glMatrixMode(GL_PROJECTION); glPopMatrix();
    glMatrixMode(GL_MODELVIEW);  glPopMatrix();
}

// состояние / ввод
static double g_days = 0.0, g_speed = 1.0;   // g_speed - суток в секунду
static bool g_paused = false, g_orbits = false, g_stars = false;
static int g_target = 3;
static float g_yaw = 0.6f, g_pitch = 0.25f, g_dist = 9.f;
static int g_eclipseReq = 0;                 // 1 - солнечное, 2 - лунное
static double g_scroll = 0.0;

static void setTarget(int t) {
    g_target = t;
    g_dist = (float)(bodyRadius(t) * (t == 0 ? 4.0 : 6.0));
    if (t == 3) g_dist = 9.f;
}

static void keyCb(GLFWwindow* w, int key, int sc, int action, int mods) {
    if (action != GLFW_PRESS) return;
    if (key == GLFW_KEY_ESCAPE) glfwSetWindowShouldClose(w, GLFW_TRUE);
    else if (key == GLFW_KEY_SPACE) g_paused = !g_paused;
    else if (key == GLFW_KEY_EQUAL || key == GLFW_KEY_KP_ADD) g_speed *= 1.5;
    else if (key == GLFW_KEY_MINUS || key == GLFW_KEY_KP_SUBTRACT) g_speed /= 1.5;
    else if (key == GLFW_KEY_R) g_speed = -g_speed;
    else if (key >= GLFW_KEY_0 && key <= GLFW_KEY_8) setTarget(key - GLFW_KEY_0);
    else if (key == GLFW_KEY_M) setTarget(9);
    else if (key == GLFW_KEY_O) g_orbits = !g_orbits;
    else if (key == GLFW_KEY_S) g_stars = !g_stars;
    else if (key == GLFW_KEY_E) g_eclipseReq = 1;
    else if (key == GLFW_KEY_L) g_eclipseReq = 2;
}

static void scrollCb(GLFWwindow*, double, double dy) { g_scroll += dy; }

// main
int main() {

    glfwInit();

    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 2);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 1);
    glfwWindowHint(GLFW_DEPTH_BITS, 24);

    // 2. Create Window
    GLFWwindow* window = glfwCreateWindow(1280, 720, "Solar System", NULL, NULL);
    if (window == NULL) {
        std::cout << "Failed to create GLFW window" << std::endl;
        glfwTerminate();
        return -1;
    }
    glfwMakeContextCurrent(window);
    glfwSwapInterval(1);

    // 3. Initialize GLAD
    if (!gladLoadGLLoader((GLADloadproc)glfwGetProcAddress)) {
        std::cout << "Failed to initialize GLAD" << std::endl;
        return -1;
    }

    glfwSetKeyCallback(window, keyCb);
    glfwSetScrollCallback(window, scrollCb);

    glEnable(GL_DEPTH_TEST);
    glEnable(GL_CULL_FACE);
    glEnable(GL_NORMALIZE);
    glEnable(GL_TEXTURE_2D);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);

    GLfloat matWhite[4] = {1, 1, 1, 1}, matNone[4] = {0, 0, 0, 1};
    glMaterialfv(GL_FRONT_AND_BACK, GL_AMBIENT_AND_DIFFUSE, matWhite);
    glMaterialfv(GL_FRONT_AND_BACK, GL_SPECULAR, matNone);
    glMaterialfv(GL_FRONT_AND_BACK, GL_EMISSION, matNone);

    createTextures();
    buildSphere();

    // звёзды (по желанию, клавиша S)
    std::vector<float> stars;
    for (int i = 0; i < 2500; i++) {
        float x = (float)std::rand() / RAND_MAX * 2 - 1, y = (float)std::rand() / RAND_MAX * 2 - 1,
              z = (float)std::rand() / RAND_MAX * 2 - 1;
        float l = std::sqrt(x * x + y * y + z * z);
        if (l < 0.01f || l > 1.f) { i--; continue; }
        stars.push_back(x / l * 3000.f); stars.push_back(y / l * 3000.f); stars.push_back(z / l * 3000.f);
    }

    std::cout << "ЛКМ - вращение, колесо - масштаб, 0..8 - Солнце/планеты, M - Луна\n"
                 "E / L - солнечное / лунное затмение, SPACE - пауза, +/- - скорость, R - реверс\n"
                 "O - орбиты, S - звёзды" << std::endl;

    double lastTime = glfwGetTime(), titleTime = 0;
    double lastX = 0, lastY = 0;
    glfwGetCursorPos(window, &lastX, &lastY);
    setTarget(3);

    // 4. Render Loop
    while (!glfwWindowShouldClose(window)) {
        double now = glfwGetTime();
        double dt = now - lastTime;
        lastTime = now;
        if (!g_paused) g_days += dt * g_speed;

        // ввод камеры
        double mx, my;
        glfwGetCursorPos(window, &mx, &my);
        if (glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_LEFT) == GLFW_PRESS) {
            g_yaw -= (float)(mx - lastX) * 0.005f;
            g_pitch += (float)(my - lastY) * 0.005f;
            if (g_pitch > 1.45f) g_pitch = 1.45f;
            if (g_pitch < -1.45f) g_pitch = -1.45f;
        }
        lastX = mx; lastY = my;
        if (g_scroll != 0.0) {
            g_dist *= (float)std::pow(0.9, g_scroll);
            g_scroll = 0.0;
        }
        float minDist = (float)(bodyRadius(g_target) * 1.3);
        if (g_dist < minDist) g_dist = minDist;
        if (g_dist > 3000.f) g_dist = 3000.f;

        // переход к затмению
        if (g_eclipseReq) {
            bool solar = (g_eclipseReq == 1);
            double t;
            if (findEclipse(solar, g_days + 0.3, t)) {
                g_days = t;
                Vec3 P0[10];
                computeAll(g_days, P0);
                Vec3 sd = norm(mul(P0[3], -1.0));   // направление на Солнце
                setTarget(solar ? 3 : 9);
                g_dist = solar ? 7.f : 2.0f;
                g_yaw = (float)(std::atan2(sd.x, sd.z) + 0.7);
                g_pitch = 0.3f;
                std::cout << (solar ? "Солнечное" : "Лунное") << " затмение, сутки " << g_days << std::endl;
            }
            g_eclipseReq = 0;
        }

        // положения тел
        Vec3 P[10];
        computeAll(g_days, P);
        Vec3 tgt = P[g_target];

        int fw, fh;
        glfwGetFramebufferSize(window, &fw, &fh);
        if (fh == 0) fh = 1;
        glViewport(0, 0, fw, fh);

        glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

        // проекция
        double aspect = (double)fw / fh;
        double nearp = std::fmax(0.02, g_dist * 0.02), farp = 9000.0;
        double hh = nearp * std::tan(0.5 * 50.0 * DEG), ww = hh * aspect;
        glMatrixMode(GL_PROJECTION);
        glLoadIdentity();
        glFrustum(-ww, ww, -hh, hh, nearp, farp);

        // камера (lookAt вручную)
        Vec3 off = {std::cos(g_pitch) * std::sin(g_yaw) * g_dist, std::sin(g_pitch) * g_dist,
                    std::cos(g_pitch) * std::cos(g_yaw) * g_dist};
        Vec3 eye = add(tgt, off);
        Vec3 f = norm(sub(tgt, eye));
        Vec3 s = norm(cross(f, Vec3{0, 1, 0}));
        Vec3 u = cross(s, f);
        GLfloat view[16] = {
            (GLfloat)s.x, (GLfloat)u.x, (GLfloat)-f.x, 0,
            (GLfloat)s.y, (GLfloat)u.y, (GLfloat)-f.y, 0,
            (GLfloat)s.z, (GLfloat)u.z, (GLfloat)-f.z, 0,
            (GLfloat)-dot(s, eye), (GLfloat)-dot(u, eye), (GLfloat)dot(f, eye), 1};
        glMatrixMode(GL_MODELVIEW);
        glLoadMatrixf(view);

        // звёзды и орбиты (необязательно)
        if (g_stars) {
            glDisable(GL_LIGHTING); glDisable(GL_TEXTURE_2D);
            glPushMatrix();
            glTranslated(eye.x, eye.y, eye.z);
            glPointSize(1.5f);
            glColor3f(0.8f, 0.8f, 0.9f);
            glBegin(GL_POINTS);
            for (size_t i = 0; i + 2 < stars.size(); i += 3) glVertex3f(stars[i], stars[i + 1], stars[i + 2]);
            glEnd();
            glPopMatrix();
            glEnable(GL_TEXTURE_2D);
        }
        if (g_orbits) {
            glDisable(GL_LIGHTING); glDisable(GL_TEXTURE_2D);
            glColor3f(0.35f, 0.35f, 0.45f);
            for (int i = 0; i < 8; i++) {
                glBegin(GL_LINE_LOOP);
                for (int k = 0; k < 360; k++) {
                    Vec3 q = orbitPos(PL[i].a * AU, PL[i].e, PL[i].incl, PL[i].node, PL[i].peri, 2 * PI * k / 360);
                    glVertex3d(q.x, q.y, q.z);
                }
                glEnd();
            }
            glBegin(GL_LINE_LOOP);
            for (int k = 0; k < 120; k++) {
                Vec3 q = add(P[3], orbitPos(MOON_A, MOON_E, MOON_INCL, MOON_NODE, MOON_PERI, 2 * PI * k / 120));
                glVertex3d(q.x, q.y, q.z);
            }
            glEnd();
            glEnable(GL_TEXTURE_2D);
        }

        // освещение: Солнце - точечный источник в начале координат
        GLfloat black[4] = {0, 0, 0, 1};
        GLfloat sunPos[4] = {0, 0, 0, 1};
        GLfloat sunDif[4] = {1.0f, 0.97f, 0.90f, 1};
        glLightfv(GL_LIGHT0, GL_POSITION, sunPos);
        glLightfv(GL_LIGHT0, GL_DIFFUSE, sunDif);
        glLightfv(GL_LIGHT0, GL_AMBIENT, black);
        glLightfv(GL_LIGHT0, GL_SPECULAR, black);
        // LIGHT1 - "анти-солнце" только для Земли: освещает ночную сторону ночной текстурой
        Vec3 anti = norm(P[3]);
        GLfloat l1Pos[4] = {(GLfloat)anti.x, (GLfloat)anti.y, (GLfloat)anti.z, 0};
        GLfloat l1Dif[4] = {1.0f, 0.85f, 0.60f, 1};
        glLightfv(GL_LIGHT1, GL_POSITION, l1Pos);
        glLightfv(GL_LIGHT1, GL_DIFFUSE, l1Dif);
        glLightfv(GL_LIGHT1, GL_AMBIENT, black);
        glLightfv(GL_LIGHT1, GL_SPECULAR, black);

        // фоновый свет: неосвещённая сторона видна; тени затмений рисуются поверх и остаются
        GLfloat amb[4] = {0.30f, 0.30f, 0.33f, 1};
        glLightModelfv(GL_LIGHT_MODEL_AMBIENT, amb);

        // Солнце (без освещения)
        glDisable(GL_LIGHTING);
        glColor3f(1, 1, 1);
        glBindTexture(GL_TEXTURE_2D, tex[T_SUN]);
        drawBody(P[0], 0.f, (GLfloat)std::fmod(360.0 * g_days / 25.4, 360.0), (float)SUN_R);

        // планеты (кроме Земли)
        glEnable(GL_LIGHTING);
        glEnable(GL_LIGHT0);
        glDisable(GL_LIGHT1);
        const int planetTex[8] = {T_MERCURY, T_VENUS, T_EARTH_DAY, T_MARS, T_JUPITER, T_SATURN, T_URANUS, T_NEPTUNE};
        for (int i = 0; i < 8; i++) {
            if (i == 2) continue;
            glBindTexture(GL_TEXTURE_2D, tex[planetTex[i]]);
            float spin = (float)std::fmod(360.0 * g_days / PL[i].spin, 360.0);
            drawBody(P[i + 1], (float)PL[i].tilt, spin, (float)PL[i].radius);
        }

        // Земля: день -> (тень Луны) -> ночь
        float earthSpin = (float)std::fmod(360.0 * g_days / PL[2].spin, 360.0);
        float earthTilt = (float)PL[2].tilt;
        glBindTexture(GL_TEXTURE_2D, tex[T_EARTH_DAY]);
        drawBody(P[3], earthTilt, earthSpin, (float)EARTH_R);

        bool earthShadow = setupShadow(P[9], MOON_R, P[3], EARTH_R);   // солнечное затмение
        if (earthShadow)
            shadowPass([&]() { drawBody(P[3], earthTilt, earthSpin, (float)EARTH_R); });

        {   // ночная сторона: огни городов, добавляются поверх (аддитивно)
            GLfloat zero[4] = {0, 0, 0, 1};
            glLightModelfv(GL_LIGHT_MODEL_AMBIENT, zero);
            glDisable(GL_LIGHT0);
            glEnable(GL_LIGHT1);
            glEnable(GL_BLEND);
            glBlendFunc(GL_ONE, GL_ONE);
            glDepthMask(GL_FALSE);
            glDepthFunc(GL_LEQUAL);
            glEnable(GL_POLYGON_OFFSET_FILL);
            glPolygonOffset(-1.f, -1.f);
            glBindTexture(GL_TEXTURE_2D, tex[T_EARTH_NIGHT]);
            drawBody(P[3], earthTilt, earthSpin, (float)EARTH_R);
            glDisable(GL_POLYGON_OFFSET_FILL);
            glDepthFunc(GL_LESS);
            glDepthMask(GL_TRUE);
            glDisable(GL_BLEND);
            glDisable(GL_LIGHT1);
            glEnable(GL_LIGHT0);
            glLightModelfv(GL_LIGHT_MODEL_AMBIENT, amb);
        }

        // Луна (всегда повёрнута к Земле одной стороной) + тень Земли
        {
            Vec3 toEarth = sub(P[3], P[9]);
            float moonSpin = (float)(std::atan2(-toEarth.z, toEarth.x) / DEG);
            glBindTexture(GL_TEXTURE_2D, tex[T_MOON]);
            drawBody(P[9], 0.f, moonSpin, (float)MOON_R);
            bool moonShadow = setupShadow(P[3], EARTH_R, P[9], MOON_R); // лунное затмение
            if (moonShadow)
                shadowPass([&]() { drawBody(P[9], 0.f, moonSpin, (float)MOON_R); });
        }

        // кольца Сатурна: та же сфера, сплющенная в диск
        {
            float r = (float)PL[5].radius;
            glEnable(GL_BLEND);
            glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
            glDepthMask(GL_FALSE);
            glBindTexture(GL_TEXTURE_2D, tex[T_RING]);
            drawBody(P[6], (float)PL[5].tilt, 0.f, 2.27f * r, 0.002f * r, 2.27f * r);
            glDepthMask(GL_TRUE);
            glDisable(GL_BLEND);
        }

        // плашки с названиями
        drawLabels(P, eye, f, s, u, fw, fh);

        // заголовок окна
        if (now - titleTime > 0.25) {
            titleTime = now;
            char buf[160];
            std::snprintf(buf, sizeof(buf), "Solar System | day %.1f | speed %.2f d/s%s",
                          g_days, g_speed, g_paused ? " | PAUSE" : "");
            glfwSetWindowTitle(window, buf);
        }

        // Swap buffers and poll IO events
        glfwSwapBuffers(window);
        glfwPollEvents();
    }

    // 5. Cleanup
    glfwTerminate();
    return 0;
}
