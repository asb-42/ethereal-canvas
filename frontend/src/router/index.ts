import { createRouter, createWebHashHistory } from 'vue-router'

import GenerateView from '../views/GenerateView.vue'
import EditView from '../views/EditView.vue'
import JobsView from '../views/JobsView.vue'
import ModelsView from '../views/ModelsView.vue'
import ModelManagerView from '../views/ModelManagerView.vue'
import PlaceholderView from '../views/PlaceholderView.vue'
import SettingsView from '../views/SettingsView.vue'
import VideoView from '../views/VideoView.vue'
import AssetsView from '../views/AssetsView.vue'
import ComponentsView from '../views/ComponentsView.vue'

// Hash history: the SPA is served as static files by FastAPI, so no server
// route rewriting is required (docs/plans/02-frontend-migration.md §6).
export default createRouter({
  history: createWebHashHistory(),
  routes: [
    { path: '/', name: 'generate', component: GenerateView },
    { path: '/edit', name: 'edit', component: EditView },
    { path: '/jobs', name: 'jobs', component: JobsView },
    { path: '/models', name: 'models', component: ModelsView },
    { path: '/model-manager', name: 'model-manager', component: ModelManagerView },
    { path: '/assets', name: 'assets', component: AssetsView },
    { path: '/components', name: 'components', component: ComponentsView },
    { path: '/video', name: 'video', component: VideoView },
    { path: '/settings', name: 'settings', component: SettingsView },
  ],
})
