"use strict";

// Evaluate each mutation against the frozen layers underneath the active triangle.
// Only pixels inside the proposal can change its score.
class EvolutionPainting {
  constructor(image) {
    this.width = image.width;
    this.height = image.height;
    this.target = image.data;
    this.errors = new Uint32Array(this.width * this.height);
    this.layers = [];
    this.candidate = null;
    this.generation = 0;
    this.trials = 0;
    this.finished = false;

    this.background = [0, 1, 2].map(channel => {
      let sum = 0;
      for (let i = channel; i < this.target.length; i += 4) sum += this.target[i];
      return Math.round(sum / this.errors.length);
    });
    for (let i = 0; i < this.errors.length; i++) {
      this.errors[i] = this.pixelError(i, this.background);
    }
    this.totalError = this.errors.reduce((sum, error) => sum + error, 0);
    for (let i = 0; i < 16; i++) {
      const vertices = this.randomTriangle(false);
      const pixel = 4 * this.randomPixel();
      this.commit({vertices, color: this.target.slice(pixel, pixel + 3)});
    }
  }

  randomPixel() {
    return Math.floor(Math.random() * this.errors.length);
  }

  pixelError(pixel, color) {
    const i = pixel * 4;
    return (this.target[i] - color[0]) ** 2 + (this.target[i + 1] - color[1]) ** 2
      + (this.target[i + 2] - color[2]) ** 2;
  }

  randomTriangle(guided) {
    let pixel = this.randomPixel();
    if (guided) {
      for (let i = 0; i < 8; i++) {
        const other = this.randomPixel();
        if (this.errors[other] > this.errors[pixel]) pixel = other;
      }
    }
    const x = pixel % this.width + 0.5;
    const y = Math.floor(pixel / this.width) + 0.5;
    const angle = Math.random() * 2 * Math.PI;
    const radius = guided ? 0.025 + Math.random() ** 2 * 0.48 : 0.12 + Math.random() * 0.36;
    return Array.from({length: 3}, (_, i) => {
      const a = angle + (i + Math.random() * 0.4) * 2 * Math.PI / 3;
      return [x + Math.cos(a) * this.width * radius, y + Math.sin(a) * this.height * radius];
    });
  }

  // Half-open scanlines cover each pixel whose centre falls inside the triangle.
  scan(vertices, visit) {
    const ys = vertices.map(point => point[1]);
    const first = Math.max(0, Math.ceil(Math.min(...ys) - 0.5));
    const end = Math.min(this.height, Math.ceil(Math.max(...ys) - 0.5));
    for (let y = first; y < end; y++) {
      const cy = y + 0.5;
      let left = Infinity, right = -Infinity;
      for (let i = 0; i < 3; i++) {
        const [ax, ay] = vertices[i], [bx, by] = vertices[(i + 1) % 3];
        if ((ay > cy) === (by > cy)) continue;
        const x = ax + (cy - ay) * (bx - ax) / (by - ay);
        left = Math.min(left, x);
        right = Math.max(right, x);
      }
      const start = Math.max(0, Math.ceil(left - 0.5));
      const stop = Math.min(this.width, Math.ceil(right - 0.5));
      if (start < stop) visit(y * this.width + start, y * this.width + stop);
    }
  }

  score(vertices) {
    let n = 0, red = 0, green = 0, blue = 0, oldError = 0, squares = 0;
    this.scan(vertices, (start, end) => {
      n += end - start;
      for (let pixel = start; pixel < end; pixel++) {
        const i = pixel * 4;
        const r = this.target[i], g = this.target[i + 1], b = this.target[i + 2];
        red += r;
        green += g;
        blue += b;
        squares += r*r + g*g + b*b;
        oldError += this.errors[pixel];
      }
    });
    if (!n) return null;
    // The per-channel mean minimizes squared error for this triangle.
    const color = [red, green, blue].map(sum => Math.round(sum / n));
    const [r, g, b] = color;
    const newError = squares - 2 * (r*red + g*green + b*blue) + n * (r*r + g*g + b*b);
    return {vertices, color, gain: oldError - newError};
  }

  commit(triangle) {
    this.scan(triangle.vertices, (start, end) => {
      for (let pixel = start; pixel < end; pixel++) {
        const error = this.pixelError(pixel, triangle.color);
        this.totalError += error - this.errors[pixel];
        this.errors[pixel] = error;
      }
    });
    this.layers.push(triangle);
  }

  step() {
    if (this.finished) return;
    this.generation++;
    this.trials++;
    let vertices;
    if (this.candidate && Math.random() < 0.75) {
      vertices = this.candidate.vertices.map(point => [...point]);
      const point = vertices[Math.floor(Math.random() * 3)];
      const amount = 0.01 + Math.random() ** 2 * 0.3;
      point[0] += (Math.random() * 2 - 1) * this.width * amount;
      point[1] += (Math.random() * 2 - 1) * this.height * amount;
    } else {
      vertices = this.randomTriangle(true);
    }
    const proposal = this.score(vertices);
    if (proposal && proposal.gain > (this.candidate?.gain ?? 0)) this.candidate = proposal;
    if (this.trials >= 80 && this.candidate) {
      this.commit(this.candidate);
      this.candidate = null;
      this.trials = 0;
    }
    this.finished = this.totalError === 0 || this.layers.length >= 400 || this.trials >= 800;
  }

  get rmse() {
    const error = this.totalError - (this.candidate?.gain ?? 0);
    return Math.sqrt(error / (3 * this.errors.length));
  }

  draw(canvas) {
    const ctx = canvas.getContext("2d");
    ctx.setTransform(canvas.width / this.width, 0, 0, canvas.height / this.height, 0, 0);
    ctx.fillStyle = `rgb(${this.background.join(",")})`;
    ctx.fillRect(0, 0, this.width, this.height);
    const shapes = this.candidate ? [...this.layers, this.candidate] : this.layers;
    for (const {vertices, color} of shapes) {
      ctx.fillStyle = `rgb(${color.join(",")})`;
      ctx.beginPath();
      ctx.moveTo(...vertices[0]);
      ctx.lineTo(...vertices[1]);
      ctx.lineTo(...vertices[2]);
      ctx.closePath();
      ctx.fill();
    }
  }
}
