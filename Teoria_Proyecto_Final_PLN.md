# Teoría del proyecto final de Procesamiento de Lenguaje Natural

Este texto acompaña el [cuaderno de prácticas](Proyecto_Final_PLN_ProMax.ipynb). Sigue el orden del proyecto. Las preguntas del segundo parcial se desarrollan en los módulos de representación vectorial, reducción dimensional y redes neuronales.

## 01. Fundamentos de IA y PLN

En PLN, la representación que elegimos determina qué puede distinguir un programa. Si guardamos solo las palabras de «el perro mordió al hombre», perdemos quién realizó la acción. Si guardamos también el orden, podemos empezar a recuperar esa información. El contexto también importa. «Voy al banco» admite varias interpretaciones y una mención posterior a un depósito favorece la lectura financiera.

Un **lenguaje formal** sobre un alfabeto finito $\Sigma$ es un subconjunto $L\subseteq\Sigma^*$, donde $\Sigma^*$ contiene todas las cadenas finitas sobre el alfabeto. Un **autómata finito determinista** se define por $(Q,\Sigma,\delta,q_0,F)$. El conjunto $Q$ contiene los estados, $\delta:Q\times\Sigma\to Q$ indica a dónde ir al leer un símbolo, $q_0$ es el estado inicial y $F$ reúne los estados de aceptación. Una cadena se acepta si el autómata termina en un estado de $F$.

Para reconocer cadenas binarias que terminan en «01», se puede empezar en A y aceptar únicamente en C.

| Estado | Lee 0 | Lee 1 |
|---|---|---|
| A, sin sufijo útil | B | A |
| B, termina en 0 | B | C |
| C, termina en 01 | B | A |

La cadena «101» termina en C. Al añadir un «1», el autómata vuelve a A. Este tipo de memoria funciona bien para validar formatos y patrones sencillos. En una conversación, en cambio, la información relevante puede aparecer mucho antes o depender de lo que ambas personas saben.

El **Test de Turing** propone evaluar si, mediante una conversación escrita, un juez puede distinguir a una máquina de una persona. La **Habitación China** de Searle pregunta si seguir reglas y producir respuestas apropiadas basta para hablar de comprensión. En el laboratorio de calaveritas, ambos temas ayudan a plantear evaluaciones diferentes. Un poema puede sonar fluido y aun así perder el remate o incumplir la rima.

## 02. Preprocesamiento y morfología

**Tokenizar** a grandes rasgos es decidir qué fragmentos del texto se contarán como unidades. Separar por espacios funciona como primer intento, aunque «cometa» y «cometa,» quedarían como tokens distintos. Las reglas del tokenizador pueden separar la puntuación y tratar contracciones o casos especiales.

**Normalizar** lleva distintas formas a una representación común. Si $f$ convierte cada token a minúsculas, podemos escribir $x\sim y$ cuando $f(x)=f(y)$. 
Observacion: La igualdad hace que esta relación sea reflexiva, simétrica y transitiva. Es decir una relación de equivalencia.
 Cada clase de equivalencia agrupa las formas que el programa cuenta juntas. Así, «Kite» y «kite» aportan al mismo conteo.

| Operación | Qué hace | Ejemplo |
|---|---|---|
| Filtrar palabras frecuentes o *stopwords* | Retira tokens de una lista definida para la tarea | Quitar «el» o «de» al buscar términos temáticos |
| *Stemming* | Recorta formas para agrupar variantes | En inglés, *studies* puede quedar como *studi* |
| Lematización | Busca la forma de diccionario | «corrieron» → «correr» |
| Etiquetado gramatical  | Asigna una categoría atendiendo al contexto | «bajo» es verbo en «yo bajo» y preposición en «bajo la mesa» |



## 03. Representación vectorial y similitud

Con un vocabulario fijo de $p$ términos, la **bolsa de palabras** (bag of words) representa cada documento mediante $p$ coordenadas. Cada coordenada guarda la presencia o el conteo de un término. El producto punto entre vectores binarios cuenta cuántos términos comparten. Con conteos, una palabra repetida puede aportar más.

**TF-IDF** combina la frecuencia dentro del documento con la rareza en la colección. Para $N$ documentos, si $\operatorname{df}(t)$ cuenta en cuántos aparece el término $t$, una convención suavizada es

$$
\operatorname{idf}(t)=\log\frac{1+N}{1+\operatorname{df}(t)}+1,\qquad
w_{dt}=\operatorname{tf}(t,d)\operatorname{idf}(t).
$$

Para vectores no nulos $x,y$, la similitud coseno $x^\top y/(\|x\|_2\|y\|_2)$ mide la alineación de las direcciones. La distancia euclidiana $\|x-y\|_2$ mide qué tan lejos están los puntos. Para vectores unitarios, $\|x-y\|_2^2=2(1-\cos(x,y))$. En ese caso, ambas medidas ordenan a los vecinos de la misma manera. 

**Jaccard** compara conjuntos de tokens con $|A\cap B|/|A\cup B|$ si la unión es no vacía. 

**Levenshtein** mide el mínimo número de inserciones, eliminaciones y sustituciones entre cadenas. Sirve, por ejemplo, para buscar correcciones de «gto».

### Unigramas, orden y tamaño del vocabulario

Las frases «el perro mordió al hombre» y «el hombre mordió al perro» tienen los mismos conteos. Por eso sus vectores de unigramas,  coinciden. Los bigramas distinguen «perro mordió» de «hombre mordió». Un $n$-grama conserva una secuencia contigua de $n$ tokens, algo útil para expresiones como «no me gustó». Para un vocabulario de $p$ tokens hay hasta $p^n$ secuencias posibles. En un corpus finito se observan muchas menos, pero al crecer $n$ aumenta la probabilidad de que cada secuencia sea rara. Esto puede producir matrices dispersas y un modelo que memoriza frases sin generalizar.

### Sinónimos y vectores preentrenados

Con respecto a la similitud, sustituir «médico» por «doctor» ayuda a ver el efecto del vocabulario. «El médico curó al paciente» y «El doctor curó al paciente» tienen cuatro de cinco tokens en común y su coseno con conteos es $4/5$. Si consideramos únicamente «médico» y «doctor», el coseno de conteos es cero. El significado parecido no se refleja automáticamente en esa representación.

Un **embedding** representa cada palabra con un vector denso aprendido a partir de su contexto. Word2Vec usa tareas de predicción entre palabras y sus contextos locales. GloVe aprovecha estadísticas globales de coocurrencia. En la práctica con GloVe se puede comparar el coseno entre *dog* y *cat* o buscar vecinos de una combinación de vectores como «rey − hombre + mujer». La analogía es un resultado empírico y depende del modelo. Para detectar un término intruso, se puede comparar cada vector con el centro de los demás y buscar el menos alineado.

**LSA** aprende su espacio a partir de la colección que estamos analizando. Un embedding preentrenado puede aportar relaciones de un corpus externo que no aparecieron en la colección local. También puede reflejar el dominio y los sesgos de ese corpus. Un solo vector por palabra tiende a mezclar sus distintos sentidos.

## 04. Modelos probabilísticos y sentimiento

La práctica de reseñas usa **Naive Bayes multinomial**. Si $x_t$ cuenta apariciones del término $t$ y $c$ es una clase, por Bayes da $P(c\mid x)\propto P(c)P(x\mid c)$. El modelo trata las ocurrencias como extracciones independientes condicionadas a la clase. Al tomar logaritmos, se elige la clase con mayor puntuación, viendose de esta manera

$$
\log P(c)+\sum_{t=1}^p x_t\log P(t\mid c).
$$

Si $N_{ct}$ cuenta las ocurrencias del término $t$ en esa clase, el **suavizado de Laplace** estima

$$
P(t\mid c)=\frac{N_{ct}+1}{\sum_{j=1}^{p}N_{cj}+p}.
$$

Si una clase acumula 20 ocurrencias y el vocabulario tiene cinco términos, una palabra ausente recibe $1/25$. Así una sola palabra que no apareció en entrenamiento no vuelve cero la probabilidad de todo el documento. Esta sencillez resulta útil para clasificar spam o reseñas cortas. La hipótesis de independencia pierde información como el vínculo entre «muy» y «bueno».

**VADER** usa un léxico y reglas para elementos como negación y puntuación. Naive Bayes aprende a partir de ejemplos etiquetados. Una comparación concreta es probar «it is good» e «it is not good», y luego evaluar qué cambia al añadir bigramas al clasificador. Para medir generalización, se necesita reservar reseñas que no participen en el entrenamiento.

## 05. Reducción de dimensionalidad, SVD y LSA

### Qué representa cada matriz

Usamos filas para documentos y columnas para términos. Para $X\in\mathbb R^{m\times p}$ de rango $r$, la SVD reducida es $X=U\Sigma V^\top$. Las columnas de $U\in\mathbb R^{m\times r}$ y $V\in\mathbb R^{p\times r}$ son ortonormales. La diagonal de $\Sigma$ contiene $\sigma_1\ge\cdots\ge\sigma_r>0$.

| Matriz | Significado  |
|---|---|
| $U_k$ | Direcciones singulares izquierdas. Sus filas relacionan documentos con las direcciones retenidas antes de escalarlas. |
| $\Sigma_k$ | Valores singulares retenidos. El aporte de la componente $j$ a la norma de Frobenius al cuadrado es $\sigma_j^2$. |
| $V_k^\top$ | Pesos de los términos en las componentes. Corresponde a los vectores que guarda TruncatedSVD en **components_**. |
| $XV_k$ | Coordenadas proyectadas de los documentos. En la SVD exacta, $XV_k=U_k\Sigma_k$. |



#### Cómo aparecen relaciones sin coincidencia exacta

**LSA** aplica una SVD truncada a una matriz de pesos, como conteos o TF-IDF. Supongamos que un documento contiene «médico, clínica, tratamiento» y otro «doctor, clínica, tratamiento». «Clínica» y «tratamiento» ofrecen evidencia de relación aunque «médico» y «doctor» nunca salgan juntos. Ese vínculo puede extenderse entre varios documentos. Para que el corpus permita inferir una asociación necesita ofrecer patrones compartidos, directos o indirectos. Un documento puente por sí solo no garantiza que la relación sobreviva al truncamiento ni que sea sinonimia.

### Reconstrucción y teorema de Eckart–Young

Para $1\le k\le r$, $X_k=U_k\Sigma_kV_k^\top$ minimiza $\|X-B\|_F$ entre las matrices $B$ de rango a lo sumo $k$. La **norma de Frobenius** mide la raíz de la suma de cuadrados de todas las entradas. Para la SVD exacta,

$$
\|X-X_k\|_F=\sqrt{\sum_{j=k+1}^r\sigma_j^2}.
$$

Si $X\ne0$, el porcentaje de error relativo es $100\|X-X_k\|_F/\|X\|_F$. Si los valores singulares son $5,3,1$ y conservamos dos, el error absoluto es $1$ y el relativo es $100/\sqrt{35}\approx16.9\%$. Es un porcentaje de error de la matriz. Para estudiar qué se conserva en una búsqueda, también podemos comprobar si los vecinos de un documento cambian al pasar de tres dimensiones a dos. Esa comparación complementa las gráficas del 19 de octubre.

### PCA, LSA y LDA

Comparativas entre cada método:

| Método | Etiquetas | Criterio |
|---|---|---|
| PCA | No | Maximiza la varianza proyectada de los datos centrados. |
| LSA | No | Aproxima la matriz de pesos con rango bajo, usualmente sin centrar. |
| LDA, análisis discriminante lineal | Sí | Busca separar las medias de las clases en relación con su dispersión interna. |



## 06. Redes neuronales para PLN

Un **perceptrón** calcula $z=w^\top x+b$ y devuelve $\hat y=1$ si $z\ge0$, y 0 en caso contrario. Un umbral distinto puede incorporarse al sesgo $b$. Para un ejemplo con etiqueta $y$ y tasa $\eta>0$, la actualización es

$$
w\leftarrow w+\eta(y-\hat y)x,\qquad b\leftarrow b+\eta(y-\hat y).
$$

Cuando el perceptrón acierta, el factor $y-\hat y$ se hace cero. Para **OR**, $w=(1,1)$ y $b=-0.5$ separan $(0,0)$ de los otros tres puntos. Para **XOR**, los segmentos que unen los dos positivos y los dos negativos se cruzan. Una recta no puede separar esas clases. Con una capa oculta no lineal podemos combinar fronteras y resolver esa compuerta.

En Keras, una capa densa con $d$ entradas y $h$ unidades con sesgo tiene $(d+1)h$ parámetros. Una capa oculta con *tanh* permite producir características no lineales. Una salida sigmoide da una probabilidad $q$ entre 0 y 1. Para $y\in\{0,1\}$, la entropía cruzada binaria es $-y\log q-(1-y)\log(1-q)$. SGD ajusta los parámetros en dirección contraria al gradiente estimado con ejemplos o lotes. La tasa de aprendizaje escala ese paso.

El perceptrón clásico comete un número finito de errores si los ejemplos de entrenamiento forman un conjunto finito linealmente separable con margen positivo y se recorren repetidamente. En una red multicapa, una pérdida que se estabiliza durante varias épocas sugiere que el entrenamiento ha dejado de mejorar de manera apreciable. Eso por sí solo no certifica un mínimo global ni buena generalización. En la práctica de compuertas podemos comparar las cuatro predicciones de XOR con y sin activación no lineal en la capa oculta.

Una red *feedforward* transforma entradas hacia la salida pasando por sus capas. Una **CNN** aplica filtros compartidos sobre ventanas de tokens, útiles para detectar patrones locales. Una **RNN** actualiza un estado a partir del token actual y el estado anterior, lo que incorpora el orden. La práctica de Keras se concentra en capas densas. CNN y RNN extienden esa discusión al procesamiento de secuencias.

## 07. Actividad :Generación de calaveritas

**Qwen** genera un token a la vez condicionado por el prompt y por todo lo que ya escribió. Con generación voraz elige la opción con mayor puntuación. Con muestreo, subir la temperatura aplana la distribución antes de aplicar el filtro de probabilidad acumulada *top-p*. Eso aumenta la incertidumbre y puede dar lugar tanto a vocabulario más variado como a desviaciones del encargo.

En el laboratorio obeservamos que , un límite de 35 tokens puede cortar un verso si el modelo alcanza ese presupuesto antes de producir su señal de fin. Para comparar prompt y temperatura, se cambia primero el prompt con la temperatura fija y después la temperatura con el prompt fijo. Contar palabras obligatorias y versos ayuda a medir aspectos concretos. El ritmo, la rima y el remate requieren leer la salida.

