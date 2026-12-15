pub struct Rng(pub u64);

impl Rng {
    pub fn unit(&mut self) -> f64 {
        ((self.next() >> 11) as f64 + 0.5) / ((1u64 << 53) as f64)
    }

    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }

    pub fn index(&mut self, n: usize) -> usize {
        let bound = n as u64;
        let cutoff = bound.wrapping_neg() % bound;
        loop {
            let value = self.next();
            if value >= cutoff {
                return (value % bound) as usize;
            }
        }
    }

    pub fn normal(&mut self) -> f32 {
        let u = self.unit();
        let v = self.unit();
        ((-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()) as f32
    }

    pub fn shuffle(&mut self, rows: &mut [impl Sized]) {
        for i in (1..rows.len()).rev() {
            rows.swap(i, self.index(i + 1));
        }
    }
}
