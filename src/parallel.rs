use std::thread;

pub fn each<T, S, I, W>(threads: usize, items: Vec<T>, init: I, work: W)
where
    T: Send,
    I: Fn() -> S + Sync,
    W: Fn(&mut S, usize, T) + Sync,
{
    let count = items.len();
    let threads = threads.min(count);
    if threads <= 1 {
        let mut state = init();
        for (i, item) in items.into_iter().enumerate() {
            work(&mut state, i, item);
        }
        return;
    }
    let (init, work) = (&init, &work);
    thread::scope(|scope| {
        let mut rest = items.into_iter();
        for t in 0..threads {
            let first = t * count / threads;
            let part: Vec<T> = rest.by_ref().take((t + 1) * count / threads - first).collect();
            scope.spawn(move || {
                let mut state = init();
                for (i, item) in part.into_iter().enumerate() {
                    work(&mut state, first + i, item);
                }
            });
        }
    });
}

pub fn each_row<T, W>(threads: usize, data: &mut [T], width: usize, work: W)
where
    T: Send,
    W: Fn(usize, &mut [T]) + Sync,
{
    let rows: Vec<&mut [T]> = data.chunks_exact_mut(width).collect();
    each(threads, rows, || (), |_, y, row| work(y, row));
}
