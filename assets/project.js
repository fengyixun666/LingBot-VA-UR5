const experiments = JSON.parse(document.getElementById('comparisons').textContent);
const tabs = [...document.querySelectorAll('.choices button')];
const rows = [...document.querySelectorAll('.row')];

function display(index) {
  const {values, note} = experiments[index];
  const ceiling = Math.max(...values.map(value => value[1]));
  tabs.forEach((button, i) => button.setAttribute('aria-pressed', String(i === index)));
  rows.forEach((row, i) => {
    const [label, amount, formatted] = values[i];
    row.querySelector('span').textContent = label;
    row.querySelector('strong').textContent = formatted;
    row.querySelector('i').style.width = (100 * amount / ceiling) + '%';
  });
  document.getElementById('finding').textContent = note;
}

tabs.forEach((button, i) => button.addEventListener('click', () => display(i)));
display(0);

const player = document.querySelector('video');
if (!matchMedia('(prefers-reduced-motion: reduce)').matches && !navigator.connection?.saveData) {
  player.play().catch(() => { /* Native play controls remain available. */ });
}
