import { createRouter, createWebHashHistory } from 'vue-router'

import GenerateView from '../views/GenerateView.vue'
import EditView from '../views/EditView.vue'
import JobsView from '../views/JobsView.vue'
import ModelsView from '../views/ModelsView.vue'
import PlaceholderView from '../views/PlaceholderView.vue'
import SettingsView from '../views/SettingsView.vue'

// Hash history: the SPA is served as static files by FastAPI, so no server
// route rewriting is required (docs/plans/02-frontend-migration.md §6).
export default createRouter({
  history: createWebHashHistory(),
  routes: [
    { path: '/', name: 'generate', component: GenerateView },
    { path: '/edit', name: 'edit', component: EditView },
    { path: '/jobs', name: 'jobs', component: JobsView },
    { path: '/models', name: 'models', component: ModelsView },
    {
      path: '/assets',
      name: 'assets',
      component: PlaceholderView,
      props: { title: 'Assets', milestone: 'M4', detail: 'Asset library: scale, sort, find, lineage, reproduce.' },
    },
    {
      path: '/components',
      name: 'components',
      component: PlaceholderView,
      props: { title: 'Components', milestone: 'M5', detail: 'Refiner / VAE / LoRA stack editor.' },
    },
    {
      path: '/video',
      name: 'video',
      component: PlaceholderView,
      props: { title: 'Video', milestone: 'M3', detail: 'T2V and I2V, equal priority to image generation.' },
    },
    { path: '/settings', name: 'settings', component: SettingsView },
  ],
})
