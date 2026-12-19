const photo = document.querySelector('#photo');
const preview = document.querySelector('#preview');
const predict = document.querySelector('#predict');
const status = document.querySelector('#status');
const food = document.querySelector('#food');
let previewUrl;

const labels = {
  calories: ['Calories', 'kcal'], carbs: ['Carbs', 'g'], protein: ['Protein', 'g'],
  fat: ['Fat', 'g'], fiber: ['Fiber', 'g'], potassium: ['Potassium', 'mg'],
  vitamin_c: ['Vitamin C', 'mg'], vitamin_b6: ['Vitamin B6', 'mg'],
  vitamin_d: ['Vitamin D', 'µg'], magnesium: ['Magnesium', 'mg'],
  iron: ['Iron', 'mg'], calcium: ['Calcium', 'mg'], choline: ['Choline', 'mg'],
};
const macroKeys = ['calories', 'carbs', 'protein', 'fat', 'fiber'];

async function getJson(url, options) {
  const response = await fetch(url, options);
  const data = await response.json();
  if (!response.ok) throw new Error(typeof data.detail === 'string' ? data.detail : 'Request failed.');
  return data;
}

async function loadFoods() {
  try {
    const foods = await getJson('/api/foods');
    food.replaceChildren(...foods.map(item => new Option(item.name, item.id)));
  } catch (error) {
    status.textContent = `Could not load foods. ${error.message}`;
  }
}

photo.addEventListener('change', () => {
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  const file = photo.files[0];
  preview.hidden = !file;
  predict.disabled = !file;
  status.textContent = '';
  if (file) {
    previewUrl = URL.createObjectURL(file);
    preview.src = previewUrl;
  } else {
    preview.removeAttribute('src');
  }
});

predict.addEventListener('click', async () => {
  const file = photo.files[0];
  if (!file) return;
  if (file.size > 10 * 1024 * 1024) {
    status.textContent = 'Choose a photo smaller than 10 MB.';
    return;
  }
  const form = new FormData();
  form.append('photo', file);
  predict.disabled = true;
  status.textContent = 'Identifying food…';
  try {
    const result = await getJson('/api/predict', {method: 'POST', body: form});
    if (result.food_id) {
      food.value = result.food_id;
      status.textContent = `Suggested food: ${result.label} (${Math.round(result.confidence * 100)}% model confidence). Confirm it below.`;
    } else {
      status.textContent = `The model suggested ${result.label}. Choose a supported food below.`;
    }
  } catch (error) {
    status.textContent = error.message;
  } finally {
    predict.disabled = !photo.files.length;
  }
});

function nutrientCard(key, value) {
  const [name, unit] = labels[key];
  const card = document.createElement('div');
  card.className = 'nutrient';
  const amount = document.createElement('strong');
  amount.textContent = `${Number(value.toFixed(2))} ${unit}`;
  const label = document.createElement('span');
  label.textContent = name;
  card.append(amount, label);
  return card;
}

document.querySelector('#portion-form').addEventListener('submit', async event => {
  event.preventDefault();
  const grams = document.querySelector('#grams').value;
  try {
    const result = await getJson(`/api/nutrition/${encodeURIComponent(food.value)}?grams=${encodeURIComponent(grams)}`);
    const entries = Object.entries(result.nutrients);
    document.querySelector('#portion-title').textContent = `${result.name} · ${result.grams} g`;
    document.querySelector('#macros').replaceChildren(...entries.filter(([key]) => macroKeys.includes(key)).map(([key, value]) => nutrientCard(key, value)));
    document.querySelector('#micros').replaceChildren(...entries.filter(([key]) => !macroKeys.includes(key)).map(([key, value]) => nutrientCard(key, value)));
    document.querySelector('#results').hidden = false;
    status.textContent = '';
  } catch (error) {
    status.textContent = error.message;
  }
});

loadFoods();
